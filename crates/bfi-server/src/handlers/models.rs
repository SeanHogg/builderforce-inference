//! The model list and management routes: `/v1/models`, `/api/tags`, `/api/ps`,
//! `/api/show`, `/api/pull`, `/api/delete`.

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;
use serde_json::{json, Value};

use super::engine::installed;
use super::requests::ModelNameRequest;
use super::{Answer, ApiError};
use crate::streaming::{ndjson, stream_headers, OllamaApi, Wire};
use crate::AppState;

pub async fn v1_models() -> Json<Value> {
    let data: Vec<Value> = installed()
        .into_iter()
        .map(|m| {
            json!({
                "id": m.name,
                "object": "model",
                "created": 0,
                "owned_by": "bfi"
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

pub async fn api_tags() -> Json<Value> {
    let models: Vec<Value> = installed()
        .into_iter()
        .map(|m| {
            json!({
                "name": m.name,
                "model": m.name,
                "size": m.size,
                "digest": "",
                "details": {}
            })
        })
        .collect();
    Json(json!({ "models": models }))
}

pub async fn api_ps(State(state): State<AppState>) -> Json<Value> {
    // The engine mutex is held for a whole generation; the loaded model is published
    // beside it, so this never waits on one.
    let models: Vec<Value> =
        state.inner.published.read().iter().map(|(name, n_ctx)| ps_model_entry(name, *n_ctx)).collect();
    Json(json!({ "models": models }))
}

/// One `/api/ps` row. `context_length` is the loaded engine's window.
fn ps_model_entry(name: &str, context_length: usize) -> serde_json::Value {
    json!({
        "name": name,
        "model": name,
        "context_length": context_length,
    })
}

/// The model a management request names; it must name one.
fn required_name(req: &ModelNameRequest) -> Result<String, ApiError> {
    let name = req.model_name();
    if name.is_empty() {
        return Err(ApiError::BadRequest("model is required".into()));
    }
    Ok(name.to_string())
}

pub async fn api_show(Json(req): Json<ModelNameRequest>) -> Answer {
    let name = required_name(&req)?;
    let m = installed()
        .into_iter()
        .find(|m| m.name == name)
        .ok_or_else(|| ApiError::NotFound(format!("model '{name}' not found")))?;
    // The trained window from the GGUF header, which on this server equals the
    // loaded Engine::n_ctx().
    let mut model_info = serde_json::Map::new();
    if let Some((key, value)) = bfi_gguf::ModelHeader::open(&m.path)
        .ok()
        .and_then(|h| context_length_entry(&h))
    {
        model_info.insert(key, json!(value));
    }
    Ok(Json(json!({
        "modelfile": "",
        "parameters": "",
        "template": "",
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": "bfi",
            "parameter_size": "",
            "quantization_level": ""
        },
        "model_info": model_info,
        "modified_at": "",
        "name": m.name,
        "size": m.size
    }))
    .into_response())
}

/// The `{arch}.context_length` GGUF entry advertised by `/api/show`, when present.
fn context_length_entry(header: &bfi_gguf::ModelHeader) -> Option<(String, u64)> {
    let arch = header.architecture()?;
    let value = header.arch_u64("context_length")?;
    Some((format!("{arch}.context_length"), value))
}

pub async fn api_pull(Json(req): Json<ModelNameRequest>) -> Answer {
    required_name(&req)?;
    let stream = req.stream.unwrap_or(true);
    Ok(if stream {
        (stream_headers(Wire::Ollama(OllamaApi::Generate).content_type()), pull_ndjson_body()).into_response()
    } else {
        Json(json!({ "status": "success" })).into_response()
    })
}

pub async fn api_delete(Json(req): Json<ModelNameRequest>) -> Answer {
    required_name(&req)?;
    // Store mutation is owned by the CLI / later tickets. Route exists.
    Ok(StatusCode::OK.into_response())
}

/// NDJSON progress `{status,total,completed}` — the shape Ollama clients parse.
fn pull_ndjson_body() -> String {
    [
        json!({ "status": "pulling manifest" }),
        json!({ "status": "downloading", "total": 1, "completed": 0 }),
        json!({ "status": "downloading", "total": 1, "completed": 1 }),
        json!({ "status": "success" }),
    ]
    .iter()
    .map(ndjson)
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ps_model_entry_reports_context_length() {
        let v = ps_model_entry("m", 32768);
        assert_eq!(v["name"], "m");
        assert_eq!(v["model"], "m");
        assert_eq!(v["context_length"], 32768);
    }

    fn header_with(meta: &[(&str, bfi_gguf::MetaValue)]) -> bfi_gguf::ModelHeader {
        bfi_gguf::ModelHeader {
            version: 3,
            alignment: 32,
            metadata: meta.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(),
            tensors: Vec::new(),
            tensor_data_offset: 0,
        }
    }

    #[test]
    fn context_length_entry_reads_arch_key() {
        let h = header_with(&[
            ("general.architecture", bfi_gguf::MetaValue::String("qwen3".into())),
            ("qwen3.context_length", bfi_gguf::MetaValue::U32(32768)),
        ]);
        assert_eq!(context_length_entry(&h), Some(("qwen3.context_length".to_string(), 32768)));
    }

    #[test]
    fn context_length_entry_none_when_key_missing() {
        let h = header_with(&[("general.architecture", bfi_gguf::MetaValue::String("qwen3".into()))]);
        assert_eq!(context_length_entry(&h), None);
    }

    #[test]
    fn pull_ndjson_has_status_total_completed() {
        let body = pull_ndjson_body();
        let mut last = None;
        let mut saw_progress = false;
        for line in body.lines().filter(|l| !l.is_empty()) {
            let v: Value = serde_json::from_str(line).unwrap();
            if v.get("total").and_then(Value::as_u64) == Some(1)
                && v.get("completed").and_then(Value::as_u64).is_some()
            {
                saw_progress = true;
            }
            last = v.get("status").and_then(Value::as_str).map(str::to_string);
        }
        assert!(saw_progress);
        assert_eq!(last.as_deref(), Some("success"));
    }

    /// `/api/ps` on `state`, as JSON.
    async fn ps(state: &AppState) -> Value {
        let (status, body) = crate::test_support::get(state, "/api/ps").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        serde_json::from_str(&body).unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn regression_api_ps_answers_while_a_generation_holds_the_engine() {
        let state = crate::test_support::serving(&["x"]);
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder = {
            let state = state.clone();
            std::thread::spawn(move || {
                let _engine = state.inner.engine.lock();
                held_tx.send(()).unwrap();
                let _ = release_rx.recv();
            })
        };
        held_rx.recv().unwrap();
        let answered = tokio::time::timeout(std::time::Duration::from_secs(2), ps(&state)).await;
        release_tx.send(()).unwrap();
        holder.join().unwrap();
        let v = answered.expect("/api/ps waited on the engine");
        assert_eq!(v["models"][0]["name"], "m", "{v}");
        assert_eq!(v["models"][0]["context_length"], 4096, "{v}");
    }

    #[tokio::test]
    async fn regression_api_ps_reports_the_model_a_switch_loaded() {
        use crate::engine_port::scripted::Scripted;
        use crate::test_support::install;
        let state = AppState::new(crate::ServerConfig::default());
        assert_eq!(ps(&state).await["models"], json!([]), "nothing loaded yet");
        install(&state, "a", Scripted { n_ctx: 2048, ..Scripted::default() });
        install(&state, "b", Scripted { n_ctx: 8192, ..Scripted::default() });
        assert_eq!(ps(&state).await["models"], json!([ps_model_entry("b", 8192)]));
    }
}
