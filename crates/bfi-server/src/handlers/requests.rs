//! Request bodies of every API, and the sampling parameters they map to.

use bfi_runtime::SampleParams;
use serde::Deserialize;
use serde_json::Value;

pub use bfi_runtime::IncomingMessage;

#[derive(Debug, Deserialize)]
pub struct EmbeddingsRequest {
    #[serde(default)]
    pub(super) model: String,
    pub(super) input: EmbeddingsInput,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum EmbeddingsInput {
    One(String),
    Many(Vec<String>),
}

impl EmbeddingsInput {
    pub(super) fn texts(&self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s.clone()],
            Self::Many(v) => v.clone(),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub(super) model: String,
    #[serde(default)]
    pub(super) messages: Vec<IncomingMessage>,
    pub(super) max_tokens: Option<u32>,
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) stream: bool,
    /// OpenAI tools. Parsed and applied as decode constraints / tool_calls.
    #[serde(default)]
    pub(super) tools: Option<Value>,
    #[serde(default)]
    pub(super) tool_choice: Option<Value>,
    #[serde(default)]
    pub(super) response_format: Option<Value>,
    /// llama.cpp / Ollama GBNF. Parsed here; sampler constraint is M4 runtime.
    #[serde(default)]
    pub(super) grammar: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub(super) model: String,
    #[serde(default)]
    pub(super) prompt: Value,
    pub(super) max_tokens: Option<u32>,
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) stream: bool,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicRequest {
    #[serde(default)]
    pub(super) model: String,
    #[serde(default)]
    pub(super) messages: Vec<IncomingMessage>,
    pub(super) max_tokens: Option<u32>,
    pub(super) temperature: Option<f32>,
    pub(super) system: Option<Value>,
    #[serde(default)]
    pub(super) stream: bool,
    /// Anthropic tools; `tool_use` / `tool_result` live in message content blocks.
    #[serde(default)]
    pub(super) tools: Option<Value>,
    #[serde(default)]
    pub(super) tool_choice: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct OllamaChatRequest {
    #[serde(default)]
    pub(super) model: String,
    #[serde(default)]
    pub(super) messages: Vec<IncomingMessage>,
    #[serde(default)]
    pub(super) stream: bool,
    pub(super) options: Option<OllamaOptions>,
}

#[derive(Debug, Deserialize)]
pub struct OllamaGenerateRequest {
    #[serde(default)]
    pub(super) model: String,
    #[serde(default)]
    pub(super) prompt: String,
    #[serde(default = "default_true")]
    pub(super) stream: bool,
    pub(super) options: Option<OllamaOptions>,
}

#[derive(Debug, Deserialize, Default)]
pub(super) struct OllamaOptions {
    pub(super) temperature: Option<f32>,
    pub(super) num_predict: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub struct ModelNameRequest {
    #[serde(default)]
    model: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    pub(super) stream: Option<bool>,
}

impl ModelNameRequest {
    pub(super) fn model_name(&self) -> &str {
        if !self.model.is_empty() {
            &self.model
        } else {
            &self.name
        }
    }
}

fn default_true() -> bool {
    true
}

pub(super) fn sample_params(max_tokens: Option<u32>, temperature: Option<f32>) -> SampleParams {
    SampleParams {
        max_tokens: max_tokens.unwrap_or(256),
        temperature: temperature.unwrap_or(0.8),
        ..SampleParams::default()
    }
}

/// Sampling params from Ollama `options` (`num_predict`, `temperature`).
pub(super) fn ollama_params(options: &Option<OllamaOptions>) -> SampleParams {
    match options {
        Some(o) => sample_params(o.num_predict, o.temperature),
        None => sample_params(None, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ollama_params_maps_options_and_applies_defaults() {
        let p = ollama_params(&Some(OllamaOptions { temperature: Some(0.3), num_predict: Some(64) }));
        assert_eq!(p.max_tokens, 64);
        assert_eq!(p.temperature, 0.3);

        let p = ollama_params(&None);
        assert_eq!(p.max_tokens, 256);
        assert_eq!(p.temperature, 0.8);
    }

    #[test]
    fn ollama_request_with_num_ctx_still_parses() {
        let req: OllamaChatRequest = serde_json::from_str(
            r#"{"model":"m","options":{"num_ctx":8192,"temperature":0.5}}"#,
        )
        .unwrap();
        assert_eq!(ollama_params(&req.options).temperature, 0.5);
    }

    #[test]
    fn tools_fields_deserialize() {
        let raw = r#"{
            "model": "x",
            "messages": [{"role":"user","content":"hi"}],
            "tools": [{"type":"function","function":{"name":"f","parameters":{}}}],
            "tool_choice": "auto",
            "response_format": {"type":"json_object"},
            "grammar": "root ::= object"
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(raw).unwrap();
        assert!(req.tools.is_some());
        assert_eq!(req.tool_choice, Some(Value::String("auto".into())));
        assert!(req.response_format.is_some());
        assert_eq!(req.grammar.as_deref(), Some("root ::= object"));
    }

    #[test]
    fn tool_choice_object_deserializes() {
        let raw = r#"{
            "model": "x",
            "messages": [],
            "tool_choice": {"type":"function","function":{"name":"f"}}
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(
            req.tool_choice.as_ref().unwrap()["function"]["name"],
            "f"
        );
    }
}
