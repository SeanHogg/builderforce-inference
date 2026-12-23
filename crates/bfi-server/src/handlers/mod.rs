//! HTTP handlers, one module per API family. Generate paths return 503 when no engine
//! is loaded.

mod anthropic;
mod constraint;
mod engine;
mod models;
mod ollama;
mod openai;
mod requests;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

pub use self::anthropic::v1_messages;
pub(crate) use self::engine::{now_secs, with_loaded, ApiError};
pub use self::models::{api_delete, api_ps, api_pull, api_show, api_tags, v1_models};
pub use self::ollama::{api_chat, api_generate};
pub use self::openai::{v1_chat_completions, v1_completions, v1_embeddings};

pub async fn health() -> Json<Value> {
    Json(json!({ "status": "ok", "engine": "bfi" }))
}

pub async fn api_version() -> Json<Value> {
    Json(json!({ "version": env!("CARGO_PKG_VERSION") }))
}

/// Every non-streamed error body: `{"error": msg}` with its status.
pub(crate) fn json_error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

/// A 400 with `{"error": msg}`.
fn bad_request(msg: impl Into<String>) -> Response {
    json_error(StatusCode::BAD_REQUEST, msg)
}
