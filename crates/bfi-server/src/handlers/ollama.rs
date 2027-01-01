//! Ollama `/api/chat` and `/api/generate`.

use axum::extract::State;
use axum::response::IntoResponse;
use axum::Json;
use bfi_runtime::{apply_output_constraint, parse_output_constraint, to_chat_messages, SampleParams};
use serde_json::Value;

use super::requests::{ollama_params, OllamaChatRequest, OllamaGenerateRequest, OllamaOptions};
use super::{answer, Answer, ApiError};
use crate::streaming::{ollama_body, OllamaApi, Prompt, Wire};
use crate::AppState;

pub async fn api_chat(State(state): State<AppState>, Json(req): Json<OllamaChatRequest>) -> Answer {
    let params = constrained_params(req.format.as_ref(), &req.options)?;
    let prompt = Prompt::Chat(to_chat_messages(&req.messages));
    ollama(&state, &req.model, prompt, params, req.stream, OllamaApi::Chat).await
}

pub async fn api_generate(State(state): State<AppState>, Json(req): Json<OllamaGenerateRequest>) -> Answer {
    let params = constrained_params(req.format.as_ref(), &req.options)?;
    ollama(&state, &req.model, Prompt::Raw(req.prompt), params, req.stream, OllamaApi::Generate).await
}

/// The sampling `options` ask for, held to `format`. Ollama's clients send `""` for none.
fn constrained_params(format: Option<&Value>, options: &Option<OllamaOptions>) -> Result<SampleParams, ApiError> {
    let format = format.filter(|f| f.as_str().is_none_or(|s| !s.trim().is_empty()));
    let constraint = parse_output_constraint(format, None).map_err(ApiError::BadRequest)?;
    let mut params = ollama_params(options)?;
    apply_output_constraint(&mut params, constraint, None);
    Ok(params)
}

/// A live NDJSON stream, or the whole response: the stream's final object with all of
/// the text and the token counts.
async fn ollama(state: &AppState, model: &str, prompt: Prompt, params: SampleParams, stream: bool, api: OllamaApi) -> Answer {
    answer(state, model, prompt, params, stream, Wire::Ollama(api), |g| {
        Json(ollama_body(api, &g.name, &g.text, Some(g.usage))).into_response()
    })
    .await
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use crate::test_support::{assert_usage, serving};

    #[tokio::test]
    async fn regression_ollama_responses_report_the_real_token_counts() {
        let state = serving(&["Hel", "lo"]);
        let chat = r#"{"messages":[{"role":"user","content":"hi"}],"stream":false}"#;
        for (uri, body, text_at) in [("/api/chat", chat, "/message/content"), ("/api/generate", r#"{"prompt":"hi","stream":false}"#, "/response")] {
            let v = assert_usage(&state, uri, body, &[("/prompt_eval_count", 7), ("/eval_count", 2)]).await;
            assert_eq!(v.pointer(text_at).and_then(Value::as_str), Some("Hello"), "{uri}: {v}");
            assert_eq!(v["done"], true, "{uri}");
        }
    }
}
