//! Ollama `/api/chat` and `/api/generate`.

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bfi_runtime::{to_chat_messages, SampleParams};

use super::engine::generate;
use super::requests::{ollama_params, OllamaChatRequest, OllamaGenerateRequest};
use crate::streaming::{self, ollama_body, Prompt, Wire};
use crate::AppState;

pub async fn api_chat(State(state): State<AppState>, Json(req): Json<OllamaChatRequest>) -> Response {
    let prompt = Prompt::Chat(to_chat_messages(&req.messages));
    answer(&state, &req.model, prompt, ollama_params(&req.options), req.stream, Wire::OllamaChat).await
}

pub async fn api_generate(State(state): State<AppState>, Json(req): Json<OllamaGenerateRequest>) -> Response {
    let params = ollama_params(&req.options);
    answer(&state, &req.model, Prompt::Raw(req.prompt), params, req.stream, Wire::OllamaGenerate).await
}

/// A live NDJSON stream, or the whole response: the stream's final object with all of
/// the text and the token counts.
async fn answer(state: &AppState, model: &str, prompt: Prompt, params: SampleParams, stream: bool, wire: Wire) -> Response {
    if stream {
        return streaming::respond(state, model, prompt, params, wire).await;
    }
    match generate(state, model, prompt, params).await {
        Ok(g) => Json(ollama_body(wire, &g.name, &g.text, Some(g.usage))).into_response(),
        Err(err) => err.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use serde_json::Value;

    use crate::engine_port::scripted::{post, serving};

    #[tokio::test]
    async fn regression_ollama_responses_report_the_real_token_counts() {
        let state = serving(&["Hel", "lo"]);
        let chat = r#"{"messages":[{"role":"user","content":"hi"}],"stream":false}"#;
        for (uri, body, text_at) in [("/api/chat", chat, "/message/content"), ("/api/generate", r#"{"prompt":"hi","stream":false}"#, "/response")] {
            let (status, body) = post(&state, uri, body).await;
            assert_eq!(status, StatusCode::OK, "{uri}: {body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v.pointer(text_at).and_then(Value::as_str), Some("Hello"), "{uri}: {body}");
            assert_eq!(v["done"], true, "{uri}");
            assert_eq!((v["prompt_eval_count"].as_u64(), v["eval_count"].as_u64()), (Some(7), Some(2)), "{uri}: {body}");
        }
    }
}
