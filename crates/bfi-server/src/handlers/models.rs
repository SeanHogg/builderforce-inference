//! The model list routes: `/v1/models`, `/api/tags`, `/api/ps`, `/api/show`. The routes
//! that change the store (`/api/pull`, `/api/delete`) are [`super::manage`].

use std::path::PathBuf;

use axum::extract::State;
use axum::response::IntoResponse;
use axum::Json;
use bfi_runtime::{named_model, reported_aliases_in, InstalledModel};
use serde_json::{json, Value};

use super::device::device_into;
use super::engine::installed_in;
use super::requests::ModelNameRequest;
use super::{Answer, ApiError};
use crate::{AppState, Published};

pub async fn v1_models(State(state): State<AppState>) -> Json<Value> {
    v1_models_of(move || installed_in(&state.store_dir())).await
}

/// `/v1/models` over the store `scan` lists ([`scan_off_runtime`]); the route scans the
/// server's store ([`installed`]), a test injects its own.
async fn v1_models_of(scan: impl FnOnce() -> Vec<InstalledModel> + Send + 'static) -> Json<Value> {
    let data: Vec<Value> = scan_off_runtime(scan).await.iter().map(v1_model_entry).collect();
    Json(json!({ "object": "list", "data": data }))
}

/// `scan` on the blocking pool: the store walk is file I/O, and never stalls the async
/// workers that serve every other request. A scan task that dies is logged and lists
/// nothing, as a failed scan does.
async fn scan_off_runtime(scan: impl FnOnce() -> Vec<InstalledModel> + Send + 'static) -> Vec<InstalledModel> {
    tokio::task::spawn_blocking(scan).await.unwrap_or_else(|e| {
        eprintln!("bfi serve: store scan task failed: {e}");
        Vec::new()
    })
}

/// One `/v1/models` row. A tenant artifact (`tenant/<artifactId>`) is `owned_by: "tenant"`
/// and carries its manifest's provenance (artifact id, format, base, adapterOf, license,
/// eval summary); every other model is `owned_by: "bfi"`.
fn v1_model_entry(m: &InstalledModel) -> Value {
    let mut entry = json!({
        "id": m.name,
        "object": "model",
        "created": 0,
        "owned_by": if m.provenance.is_some() { "tenant" } else { "bfi" }
    });
    if let Some(p) = &m.provenance {
        entry["provenance"] = p.to_json();
    }
    entry
}

pub async fn api_tags(State(state): State<AppState>) -> Json<Value> {
    api_tags_of(move || installed_in(&state.store_dir())).await
}

/// `/api/tags` over the store `scan` lists, as [`v1_models_of`].
async fn api_tags_of(scan: impl FnOnce() -> Vec<InstalledModel> + Send + 'static) -> Json<Value> {
    let models: Vec<Value> = scan_off_runtime(scan).await.iter().map(api_tag_entry).collect();
    Json(json!({ "models": models }))
}

/// One `/api/tags` row; a tenant artifact's `details` is its provenance block.
fn api_tag_entry(m: &InstalledModel) -> Value {
    json!({
        "name": m.name,
        "model": m.name,
        "size": m.size,
        "digest": "",
        "details": m.provenance.as_ref().map(|p| p.to_json()).unwrap_or_else(|| json!({}))
    })
}

pub async fn api_ps(State(state): State<AppState>) -> Json<Value> {
    // The engine mutex is held for a whole generation; the loaded model is published
    // beside it, so this never waits on one.
    let models: Vec<Value> = state.inner.published.read().iter().map(ps_model_entry).collect();
    Json(json!({ "models": models }))
}

/// One `/api/ps` row: `context_length` is the loaded engine's window, `vramBytes` the most
/// GPU memory its last run held (null when not measured), `experts` (only of a model that has
/// some) where they are and what was read of them, and the keys of [`device_into`].
fn ps_model_entry(m: &Published) -> Value {
    let mut entry = json!({
        "name": m.name,
        "model": m.name,
        "context_length": m.n_ctx,
        "vramBytes": m.vram_bytes,
    });
    device_into(&m.device, &mut entry);
    if let Some(experts) = &m.experts {
        entry["experts"] = experts.to_json();
    }
    entry
}

/// The model a management request names; it must name one.
pub(super) fn required_name(req: &ModelNameRequest) -> Result<String, ApiError> {
    let name = req.model_name();
    if name.is_empty() {
        return Err(ApiError::BadRequest("model is required".into()));
    }
    Ok(name.to_string())
}

pub async fn api_show(State(state): State<AppState>, Json(req): Json<ModelNameRequest>) -> Answer {
    let name = required_name(&req)?;
    let store = state.store_dir();
    let scanned = store.clone();
    show_of(move || installed_in(&scanned), store, name).await
}

/// What the server's store has `name` as an alias of. The alias file is read on the blocking
/// pool.
pub(super) async fn alias_of(state: &AppState, name: &str) -> Result<Option<String>, ApiError> {
    let (store, name) = (state.store_dir(), name.to_string());
    Ok(tokio::task::spawn_blocking(move || reported_aliases_in(&store).remove(&name)).await?)
}

/// `/api/show` of the model `name` of `store` ([`named_model`]), whose models `scan` lists, as
/// [`v1_models_of`]. The scan and the header read (megabytes, for a large vocabulary) both run
/// on the blocking pool.
async fn show_of(scan: impl FnOnce() -> Vec<InstalledModel> + Send + 'static, store: PathBuf, name: String) -> Answer {
    let (m, model_info) = tokio::task::spawn_blocking(move || {
        let m = named_model(&scan(), &store, &name)
            .cloned()
            .ok_or_else(|| ApiError::NotFound(format!("model '{name}' not found")))?;
        let info = model_info(&m.path);
        Ok::<_, ApiError>((m, info))
    })
    .await??;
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

/// `/api/show`'s `model_info`: the trained window from the GGUF header at `path`, which on
/// this server equals the loaded Engine::n_ctx(). A header that cannot be read is written to
/// the server log and leaves it empty.
fn model_info(path: &std::path::Path) -> serde_json::Map<String, Value> {
    let header = bfi_gguf::ModelHeader::open(path)
        .inspect_err(|e| eprintln!("bfi serve: GGUF header {}: {e}", path.display()))
        .ok();
    header.as_ref().and_then(context_length_entry).map(|(key, value)| (key, json!(value))).into_iter().collect()
}

/// The `{arch}.context_length` GGUF entry advertised by `/api/show`, when present.
fn context_length_entry(header: &bfi_gguf::ModelHeader) -> Option<(String, u64)> {
    let arch = header.architecture()?;
    let value = header.arch_u64("context_length")?;
    Some((format!("{arch}.context_length"), value))
}

#[cfg(test)]
mod tests;
