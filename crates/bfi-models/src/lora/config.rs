//! `adapter_config.json`: the PEFT fields bfi reads, and refusals for the ones it cannot
//! apply (an option bfi ignored would serve a model the adapter was not trained to be).

use serde_json::Value;

use super::names::module_row;
use super::LoraError;

/// The PEFT LoRA config, as far as merging needs it.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraConfig {
    /// `r`: the rank every `lora_A` / `lora_B` pair must have.
    pub r: usize,
    /// `lora_alpha`.
    pub alpha: f32,
    /// `use_rslora`: scale by `alpha / sqrt(r)` instead of `alpha / r`.
    pub rslora: bool,
    /// `target_modules` when it is a list (a regex string is kept as `None`: the tensors
    /// the file carries are then the only statement of what it targets).
    pub target_modules: Option<Vec<String>>,
    /// `base_model_name_or_path`, for provenance.
    pub base_model: Option<String>,
}

impl LoraConfig {
    /// Parse `adapter_config.json` bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, LoraError> {
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|e| LoraError::ConfigInvalid(format!("adapter_config.json: {e}")))?;
        Self::from_value(&value)
    }

    /// Parse the config object (what a host passes as `loraAdapter.config`).
    pub fn from_value(v: &Value) -> Result<Self, LoraError> {
        let obj = v.as_object().ok_or_else(|| LoraError::ConfigInvalid("adapter_config.json: not a JSON object".into()))?;
        if let Some(kind) = obj.get("peft_type").and_then(Value::as_str) {
            if !kind.eq_ignore_ascii_case("LORA") {
                return Err(LoraError::UnsupportedOption(format!("peft_type {kind} (LORA only)")));
            }
        }
        refuse_true(obj, "use_dora", "DoRA (use_dora)")?;
        refuse_true(obj, "fan_in_fan_out", "fan_in_fan_out (Conv1D layout)")?;
        if let Some(bias) = obj.get("bias").and_then(Value::as_str) {
            if bias != "none" {
                return Err(LoraError::UnsupportedOption(format!("bias \"{bias}\" (\"none\" only)")));
            }
        }
        for key in ["rank_pattern", "alpha_pattern"] {
            if obj.get(key).and_then(Value::as_object).is_some_and(|m| !m.is_empty()) {
                return Err(LoraError::UnsupportedOption(format!("per-module {key}")));
            }
        }
        if obj.get("modules_to_save").and_then(Value::as_array).is_some_and(|m| !m.is_empty()) {
            return Err(LoraError::UnsupportedOption("modules_to_save (full module copies)".into()));
        }
        let r = obj
            .get("r")
            .and_then(Value::as_u64)
            .filter(|r| *r > 0)
            .ok_or_else(|| LoraError::Malformed("adapter_config.json needs a positive integer r".into()))?
            as usize;
        let alpha = match obj.get("lora_alpha") {
            None | Some(Value::Null) => r as f64,
            Some(a) => a.as_f64().ok_or_else(|| LoraError::Malformed("lora_alpha is not a number".into()))?,
        };
        let target_modules = parse_targets(obj.get("target_modules"))?;
        Ok(Self {
            r,
            alpha: alpha as f32,
            rslora: obj.get("use_rslora").and_then(Value::as_bool).unwrap_or(false),
            target_modules,
            base_model: obj.get("base_model_name_or_path").and_then(Value::as_str).map(str::to_string),
        })
    }

    /// The factor `B @ A` is merged with: `alpha / r`, or `alpha / sqrt(r)` with rsLoRA.
    pub fn scale(&self) -> f32 {
        let r = self.r as f32;
        if self.rslora {
            self.alpha / r.sqrt()
        } else {
            self.alpha / r
        }
    }
}

fn refuse_true(obj: &serde_json::Map<String, Value>, key: &str, what: &str) -> Result<(), LoraError> {
    if obj.get(key).and_then(Value::as_bool) == Some(true) {
        return Err(LoraError::UnsupportedOption(what.into()));
    }
    Ok(())
}

/// A listed module must be one bfi maps; `"all-linear"` and a regex string defer to the
/// tensors in the file.
fn parse_targets(v: Option<&Value>) -> Result<Option<Vec<String>>, LoraError> {
    let Some(Value::Array(items)) = v else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let name = item
            .as_str()
            .ok_or_else(|| LoraError::Malformed("target_modules holds a non-string".into()))?;
        if module_row(name).is_none() {
            return Err(LoraError::UnsupportedTarget { module: name.into(), key: "target_modules".into() });
        }
        out.push(name.to_string());
    }
    Ok(Some(out))
}
