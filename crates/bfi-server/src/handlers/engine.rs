//! The loaded engine: loading it on demand, whole completions and embeddings on a
//! blocking thread, and the error a request gets when that fails.

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bfi_runtime::{list_models, model_path, Engine, InstalledModel, SampleParams};
use serde_json::json;

use crate::streaming::{Prompt, Usage};
use crate::{AppState, Inner, Loaded};

pub(crate) enum ApiError {
    NoModel,
    Generate(String),
}

impl ApiError {
    /// The error text a client sees.
    pub(crate) fn message(&self) -> String {
        match self {
            ApiError::NoModel => "no model loaded".into(),
            ApiError::Generate(msg) => msg.clone(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        match self {
            ApiError::NoModel => (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({ "error": "no model loaded" })),
            )
                .into_response(),
            ApiError::Generate(msg) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": msg })),
            )
                .into_response(),
        }
    }
}

/// A finished completion: the model that wrote it, its text, its token counts.
pub(super) struct Generated {
    pub(super) name: String,
    pub(super) text: String,
    pub(super) usage: Usage,
}

/// Set when the request that started a generation is dropped (its client hung up), so
/// the generation stops at its next token instead of holding the engine to the end.
struct HangUp(Arc<AtomicBool>);

impl HangUp {
    fn new() -> (Self, impl FnMut(u32) -> ControlFlow<()> + Send + 'static) {
        let gone = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&gone);
        let check = move |_| if seen.load(Ordering::Relaxed) { ControlFlow::Break(()) } else { ControlFlow::Continue(()) };
        (Self(gone), check)
    }
}

impl Drop for HangUp {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// The whole completion of `prompt` on the loaded engine (non-streamed requests, and
/// streamed ones with tools enabled).
pub(super) async fn generate(
    state: &AppState,
    model: &str,
    prompt: Prompt,
    params: SampleParams,
) -> Result<Generated, ApiError> {
    let state = state.clone();
    let model = model.to_string();
    let (_hang_up, mut check) = HangUp::new();
    tokio::task::spawn_blocking(move || {
        let mut slot = state.inner.engine.lock();
        ensure_loaded(&mut slot, &state.inner, &model)?;
        let loaded = slot.as_mut().ok_or(ApiError::NoModel)?;
        let prompt = prompt.render(loaded.engine.chat_template());
        let text = loaded
            .engine
            .generate_stream(&prompt, params, &mut check)
            .map_err(|e| ApiError::Generate(e.to_string()))?;
        let usage = Usage { prompt_tokens: loaded.engine.last_prompt_tokens(), completion_tokens: loaded.engine.last_generated_tokens() };
        Ok(Generated { name: loaded.name.clone(), text, usage })
    })
    .await
    .map_err(|e| ApiError::Generate(e.to_string()))?
}

pub(super) async fn embed_texts(
    state: &AppState,
    model: String,
    texts: Vec<String>,
) -> Result<(String, Vec<Vec<f32>>), ApiError> {
    let state = state.clone();
    tokio::task::spawn_blocking(move || {
        let mut slot = state.inner.engine.lock();
        ensure_loaded(&mut slot, &state.inner, &model)?;
        let loaded = slot.as_mut().ok_or(ApiError::NoModel)?;
        let mut vectors = Vec::with_capacity(texts.len());
        for t in &texts {
            let v = loaded
                .engine
                .embed(t)
                .map_err(|e| ApiError::Generate(e.to_string()))?;
            vectors.push(v);
        }
        Ok((loaded.name.clone(), vectors))
    })
    .await
    .map_err(|e| ApiError::Generate(e.to_string()))?
}

pub(crate) fn ensure_loaded(slot: &mut Option<Loaded>, inner: &Inner, model: &str) -> Result<(), ApiError> {
    let configured = inner.model_path.as_deref();
    if let Some(loaded) = slot.as_ref() {
        if configured.is_some() {
            return Ok(());
        }
        if model.is_empty() || loaded.name == model {
            return Ok(());
        }
    }

    let path = match configured {
        Some(p) => p.to_path_buf(),
        None if !model.is_empty() => resolve_model(model),
        None => return Err(ApiError::NoModel),
    };

    match Engine::load_with(&path, inner.engine_options.clone()) {
        Ok(engine) => {
            let name = if model.is_empty() {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("default")
                    .to_string()
            } else {
                model.to_string()
            };
            *slot = Some(Loaded { name, engine });
            Ok(())
        }
        Err(_) => Err(ApiError::NoModel),
    }
}

fn resolve_model(name: &str) -> PathBuf {
    let path = model_path(name);
    if path.exists() {
        return path;
    }
    // /v1/models advertises file stems; bfi pull stores the files in repo subdirectories.
    installed().into_iter().find(|model| model.name == name)
        .map(|model| model.path).unwrap_or(path)
}

pub(super) fn installed() -> Vec<InstalledModel> {
    list_models().unwrap_or_else(|_| Vec::new())
}

pub(crate) fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_generation_runs_while_its_request_lives_and_stops_once_it_is_dropped() {
        let (hang_up, mut check) = HangUp::new();
        assert!(check(1).is_continue());
        assert!(check(2).is_continue());
        drop(hang_up); // axum drops the handler future when the client goes away
        assert!(check(3).is_break());
    }
}
