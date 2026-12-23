//! Ollama `/api/chat` and `/api/generate`.

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bfi_runtime::to_chat_messages;
use serde_json::json;

use super::engine::generate;
use super::requests::{ollama_params, OllamaChatRequest, OllamaGenerateRequest};
use crate::streaming::{self, Prompt, Wire};
use crate::AppState;

pub async fn api_chat(State(state): State<AppState>, Json(req): Json<OllamaChatRequest>) -> Response {
    let model = req.model.clone();
    let messages = to_chat_messages(&req.messages);
    let params = ollama_params(&req.options);
    if req.stream {
        return streaming::respond(&state, &model, Prompt::Chat(messages), params, Wire::OllamaChat).await;
    }
    match generate(&state, &model, Prompt::Chat(messages), params).await {
        Ok(g) => Json(json!({
            "model": g.name,
            "message": { "role": "assistant", "content": g.text },
            "done": true
        }))
        .into_response(),
        Err(err) => err.into_response(),
    }
}

pub async fn api_generate(State(state): State<AppState>, Json(req): Json<OllamaGenerateRequest>) -> Response {
    let model = req.model.clone();
    let params = ollama_params(&req.options);
    if req.stream {
        return streaming::respond(&state, &model, Prompt::Raw(req.prompt), params, Wire::OllamaGenerate).await;
    }
    match generate(&state, &model, Prompt::Raw(req.prompt), params).await {
        Ok(g) => Json(json!({
            "model": g.name,
            "response": g.text,
            "done": true
        }))
        .into_response(),
        Err(err) => err.into_response(),
    }
}
