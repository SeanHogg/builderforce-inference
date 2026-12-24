//! PEFT module names → bfi's GGUF tensor names: REGISTRY DATA, one row per projection.
//! Adding a target is one row here; nothing else branches on a module name.
//!
//! A PEFT key names one layer's projection, e.g.
//! `base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight`; its tensor is
//! `blk.3.attn_q.weight`. llama.cpp's converter permutes Q/K rows only for LLaMA-style
//! RoPE; qwen3 and qwen35 are written unpermuted, so the HF `[out, in]` matrix is the GGUF
//! matrix row for row. A qwen35 query+gate `q_proj` (twice the base's rows) is refused
//! before this mapping is used (`refuse_gated_query`): its GGUF row order is unconfirmed.

use super::LoraError;

/// Architectures whose loaders apply adapters (`general.architecture`).
pub const LORA_ARCHITECTURES: &[&str] = &["qwen3", "qwen35"];

/// One PEFT projection and the bfi tensor it adapts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModuleRow {
    /// The module path inside a decoder layer, as PEFT writes it.
    pub peft: &'static str,
    /// The GGUF tensor stem inside `blk.{i}.` (the tensor is `blk.{i}.{gguf}.weight`).
    pub gguf: &'static str,
}

pub const MODULE_TABLE: &[ModuleRow] = &[
    ModuleRow { peft: "self_attn.q_proj", gguf: "attn_q" },
    ModuleRow { peft: "self_attn.k_proj", gguf: "attn_k" },
    ModuleRow { peft: "self_attn.v_proj", gguf: "attn_v" },
    ModuleRow { peft: "self_attn.o_proj", gguf: "attn_output" },
    ModuleRow { peft: "mlp.gate_proj", gguf: "ffn_gate" },
    ModuleRow { peft: "mlp.up_proj", gguf: "ffn_up" },
    ModuleRow { peft: "mlp.down_proj", gguf: "ffn_down" },
];

/// Which half of the low-rank pair a key holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Half {
    /// `lora_A`: `[r, in]`.
    A,
    /// `lora_B`: `[out, r]`.
    B,
}

/// A parsed PEFT key: the bfi tensor it adapts and which half it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetKey {
    pub tensor: String,
    pub half: Half,
}

/// The row whose `peft` path is `module`, or whose last segment is (`target_modules`
/// lists short names like `q_proj`).
pub fn module_row(module: &str) -> Option<&'static ModuleRow> {
    MODULE_TABLE
        .iter()
        .find(|row| row.peft == module || row.peft.rsplit('.').next() == Some(module))
}

/// `…layers.{i}.{module}.lora_{A|B}[.default].weight` → its bfi tensor.
pub fn parse_key(key: &str) -> Result<TargetKey, LoraError> {
    let unsupported = |module: &str| LoraError::UnsupportedTarget { module: module.to_string(), key: key.to_string() };
    let (body, half) = split_half(key).ok_or_else(|| unsupported(key))?;
    let Some(at) = body.find("layers.") else {
        // lm_head / embed_tokens adapters sit outside the decoder layers.
        return Err(unsupported(body.rsplit('.').next().unwrap_or(body)));
    };
    let rest = &body[at + "layers.".len()..];
    let (index, module) = rest.split_once('.').ok_or_else(|| unsupported(rest))?;
    let layer: usize = index
        .parse()
        .map_err(|_| LoraError::Malformed(format!("layer index '{index}' in {key}")))?;
    let row = module_row(module).filter(|row| row.peft == module).ok_or_else(|| unsupported(module))?;
    Ok(TargetKey { tensor: format!("blk.{layer}.{}.weight", row.gguf), half })
}

fn split_half(key: &str) -> Option<(&str, Half)> {
    for (suffix, half) in [
        (".lora_A.weight", Half::A),
        (".lora_B.weight", Half::B),
        (".lora_A.default.weight", Half::A),
        (".lora_B.default.weight", Half::B),
    ] {
        if let Some(body) = key.strip_suffix(suffix) {
            return Some((body, half));
        }
    }
    None
}
