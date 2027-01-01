//! The management routes end to end over the router: a real pull against a tiny Hugging
//! Face fixture (the toy GGUF as its bytes), real deletes against a temp store, and the
//! whole lifecycle, with the configured `models_dir`/`hf_endpoint`, never the process-global
//! env.

use axum::http::StatusCode;
use serde_json::{json, Value};

use crate::test_support::{body_json, request as send};

mod abandon;
mod delete;
mod fixture;
mod lifecycle;
mod pull;

async fn delete(app: axum::Router, name: &str) -> (StatusCode, Value) {
    body_json(send(app, "DELETE", "/api/delete", &json!({ "model": name }).to_string(), Some("k")).await).await
}
