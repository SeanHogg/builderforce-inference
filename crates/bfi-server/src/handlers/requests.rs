//! Request bodies of every API, and the sampling parameters they map to.

use bfi_runtime::{RequestSeed, SampleParams};
use serde::Deserialize;
use serde_json::Value;

use super::ApiError;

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
    pub(super) seed: Option<RequestSeed>,
    #[serde(default)]
    pub(super) stream: bool,
    /// OpenAI tools. Parsed and applied as decode constraints / tool_calls.
    #[serde(default)]
    pub(super) tools: Option<Value>,
    #[serde(default)]
    pub(super) tool_choice: Option<Value>,
    #[serde(default)]
    pub(super) response_format: Option<Value>,
    /// llama.cpp / Ollama GBNF. Only the subset the sampler enforces is accepted
    /// (`bfi_runtime::output_constraint` parses it against `bfi_runtime::grammar_supported`).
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
    pub(super) seed: Option<RequestSeed>,
    #[serde(default)]
    pub(super) stream: bool,
    /// As on `/v1/chat/completions`; parsed before any model work.
    #[serde(default)]
    pub(super) response_format: Option<Value>,
    /// llama.cpp / Ollama GBNF; only the enforced subset is accepted.
    #[serde(default)]
    pub(super) grammar: Option<String>,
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
    /// Its `format` asks for structured output, which is refused; the rest is not read.
    #[serde(default)]
    pub(super) output_config: Option<Value>,
    /// The older spelling of `output_config.format`.
    #[serde(default)]
    pub(super) output_format: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct OllamaChatRequest {
    #[serde(default)]
    pub(super) model: String,
    #[serde(default)]
    pub(super) messages: Vec<IncomingMessage>,
    #[serde(default)]
    pub(super) stream: bool,
    /// Ollama `format`: `"json"` constrains decode to a JSON object; a raw schema object
    /// or `json_schema` is refused, never decoded unconstrained. `""` is no format.
    #[serde(default)]
    pub(super) format: Option<Value>,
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
    /// Ollama `format`: as on `/api/chat`.
    #[serde(default)]
    pub(super) format: Option<Value>,
    pub(super) options: Option<OllamaOptions>,
}

#[derive(Debug, Deserialize, Default)]
pub(super) struct OllamaOptions {
    pub(super) temperature: Option<f32>,
    pub(super) num_predict: Option<u32>,
    pub(super) seed: Option<RequestSeed>,
}

/// Ollama's `seed` for "a random one", its default.
const OLLAMA_RANDOM_SEED: i128 = -1;

/// `/api/show`, `/api/pull`, `/api/delete`: a model by `model` or `name`. Pull's `stream`
/// (Ollama's default: on) asks for the NDJSON progress; every other field is ignored.
#[derive(Debug, Deserialize)]
pub struct ModelNameRequest {
    #[serde(default)]
    model: String,
    #[serde(default)]
    name: String,
    stream: Option<bool>,
}

impl ModelNameRequest {
    pub(super) fn model_name(&self) -> &str {
        if !self.model.is_empty() {
            &self.model
        } else {
            &self.name
        }
    }

    /// Whether a pull streams its progress (NDJSON); Ollama's default is that it does.
    pub(super) fn wants_stream(&self) -> bool {
        self.stream.unwrap_or(true)
    }
}

fn default_true() -> bool {
    true
}

/// The sampling a request asks for; without a `seed`, one of its own.
pub(super) fn sample_params(max_tokens: Option<u32>, temperature: Option<f32>, seed: Option<&RequestSeed>) -> Result<SampleParams, ApiError> {
    let unasked = SampleParams::unasked(RequestSeed::or_fresh(seed).map_err(ApiError::BadRequest)?);
    Ok(SampleParams {
        max_tokens: max_tokens.unwrap_or(unasked.max_tokens),
        temperature: temperature.unwrap_or(unasked.temperature),
        ..unasked
    })
}

/// Sampling params from Ollama `options` (`num_predict`, `temperature`, `seed`).
pub(super) fn ollama_params(options: &Option<OllamaOptions>) -> Result<SampleParams, ApiError> {
    match options {
        Some(o) => {
            let seed = o.seed.as_ref().filter(|seed| seed.integer() != Ok(OLLAMA_RANDOM_SEED));
            sample_params(o.num_predict, o.temperature, seed)
        }
        None => sample_params(None, None, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ollama_params_maps_options_and_applies_defaults() {
        let p = ollama_params(&Some(OllamaOptions { temperature: Some(0.3), num_predict: Some(64), seed: None })).unwrap();
        assert_eq!(p.max_tokens, 64);
        assert_eq!(p.temperature, 0.3);

        let p = ollama_params(&None).unwrap();
        assert_eq!(p.max_tokens, 256);
        assert_eq!(p.temperature, 0.8);
    }

    #[test]
    fn ollama_request_with_num_ctx_still_parses() {
        let req: OllamaChatRequest = serde_json::from_str(
            r#"{"model":"m","options":{"num_ctx":8192,"temperature":0.5}}"#,
        )
        .unwrap();
        assert_eq!(ollama_params(&req.options).unwrap().temperature, 0.5);
    }

    #[test]
    fn regression_a_request_keeps_its_seed_and_one_without_gets_its_own() {
        // regression: `seed` was not read, and every request sampled from seed 0.
        for (json, want) in [("7", 7), ("0", 0), ("-9223372036854775808", 1 << 63), ("18446744073709551615", u64::MAX)] {
            let chat: ChatCompletionRequest = serde_json::from_str(&format!(r#"{{"seed":{json}}}"#)).unwrap();
            let ollama: OllamaOptions = serde_json::from_str(&format!(r#"{{"seed":{json}}}"#)).unwrap();
            assert_eq!(sample_params(None, None, chat.seed.as_ref()).unwrap().seed, want);
            assert_eq!(ollama_params(&Some(ollama)).unwrap().seed, want);
        }
        let random = || ollama_params(&serde_json::from_str(r#"{"seed":-1}"#).unwrap()).unwrap().seed;
        let absent = || sample_params(None, None, None).unwrap().seed;
        assert_ne!(random(), random());
        assert_ne!(absent(), absent());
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
