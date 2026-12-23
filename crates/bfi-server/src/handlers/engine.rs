//! The loaded engine: loading it on demand, whole completions and embeddings on a
//! blocking thread, and the error a request gets when that fails.

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use bfi_runtime::{list_models, model_path, Engine, InstalledModel, SampleParams};

use crate::engine_port::stop_if;
use crate::streaming::{Prompt, Usage};
use crate::{AppState, Inner, Loaded};

/// nginx's "client closed request": nobody is left to read it.
const CLIENT_CLOSED_REQUEST: u16 = 499;

pub(crate) enum ApiError {
    /// The request itself is wrong (400).
    BadRequest(String),
    /// What the request names does not exist (404).
    NotFound(String),
    NoModel,
    Generate(String),
    /// The client left before the engine was free; nothing was generated.
    ClientGone,
}

impl ApiError {
    /// The error text a client sees.
    pub(crate) fn message(&self) -> String {
        match self {
            ApiError::NoModel => "no model loaded".into(),
            ApiError::BadRequest(msg) | ApiError::NotFound(msg) | ApiError::Generate(msg) => msg.clone(),
            ApiError::ClientGone => "client closed the request".into(),
        }
    }

    fn status(&self) -> StatusCode {
        match self {
            ApiError::BadRequest(_) => StatusCode::BAD_REQUEST,
            ApiError::NotFound(_) => StatusCode::NOT_FOUND,
            ApiError::NoModel => StatusCode::SERVICE_UNAVAILABLE,
            ApiError::Generate(_) => StatusCode::INTERNAL_SERVER_ERROR,
            ApiError::ClientGone => StatusCode::from_u16(CLIENT_CLOSED_REQUEST).expect("499 is in 100..=999"),
        }
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        ApiError::Generate(e.to_string())
    }
}

impl From<tokio::task::JoinError> for ApiError {
    fn from(e: tokio::task::JoinError) -> Self {
        Self::from(anyhow::Error::from(e))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        super::json_error(self.status(), self.message())
    }
}

/// Run `f` on the loaded engine (loading `model` first when needed), holding the engine
/// for its duration. `gone` is asked once the engine is free, before any load or prefill:
/// a request whose client has left by then does nothing.
pub(crate) fn with_loaded<T>(
    state: &AppState,
    model: &str,
    gone: impl FnOnce() -> bool,
    f: impl FnOnce(&mut Loaded) -> Result<T, ApiError>,
) -> Result<T, ApiError> {
    let mut slot = state.inner.engine.lock();
    if gone() {
        return Err(ApiError::ClientGone);
    }
    ensure_loaded(&mut slot, &state.inner, model)?;
    f(slot.as_mut().ok_or(ApiError::NoModel)?)
}

/// [`with_loaded`] on a blocking thread, for a request that is dropped when its client
/// hangs up: `f` is told through its [`Gone`], and nothing runs if the client left while
/// the request waited for the engine.
async fn run_loaded<T, F>(state: &AppState, model: &str, f: F) -> Result<T, ApiError>
where
    T: Send + 'static,
    F: FnOnce(&mut Loaded, &Gone) -> Result<T, ApiError> + Send + 'static,
{
    let state = state.clone();
    let model = model.to_string();
    let (_hang_up, gone) = HangUp::new();
    tokio::task::spawn_blocking(move || with_loaded(&state, &model, || gone.is_set(), |loaded| f(loaded, &gone))).await?
}

/// A finished completion: the model that wrote it, its text, its token counts.
pub(super) struct Generated {
    pub(super) name: String,
    pub(super) text: String,
    pub(super) usage: Usage,
}

/// Set when the request that started a generation is dropped (its client hung up), so
/// the generation stops at its next report instead of holding the engine to the end.
struct HangUp(Arc<AtomicBool>);

/// The generation's side of a [`HangUp`].
#[derive(Clone)]
struct Gone(Arc<AtomicBool>);

impl HangUp {
    fn new() -> (Self, Gone) {
        let flag = Arc::new(AtomicBool::new(false));
        (Self(Arc::clone(&flag)), Gone(flag))
    }
}

impl Drop for HangUp {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl Gone {
    fn is_set(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    fn flow(&self) -> ControlFlow<()> {
        stop_if(self.is_set())
    }
}

/// The whole completion of `prompt` on the loaded engine (non-streamed requests, and
/// streamed ones with tools enabled). Stops once the request is dropped: before the
/// load, after the prompt, at any token.
pub(super) async fn generate(
    state: &AppState,
    model: &str,
    prompt: Prompt,
    params: SampleParams,
) -> Result<Generated, ApiError> {
    run_loaded(state, model, move |loaded, gone| {
        let prompt = prompt.render(loaded.engine.chat_template());
        let text = loaded.engine.generate_events(&prompt, params, &mut |_| gone.flow())?;
        Ok(Generated { name: loaded.name.clone(), text, usage: loaded.engine.usage() })
    })
    .await
}

/// One vector per text, the model's name, and the tokens read. Stops between texts once
/// the request is dropped.
pub(super) async fn embed_texts(
    state: &AppState,
    model: String,
    texts: Vec<String>,
) -> Result<(String, Vec<Vec<f32>>, usize), ApiError> {
    run_loaded(state, &model, move |loaded, gone| {
        let mut vectors = Vec::with_capacity(texts.len());
        let mut tokens = 0;
        for t in &texts {
            if gone.is_set() {
                return Err(ApiError::ClientGone);
            }
            let (v, n) = loaded.engine.embed_counted(t)?;
            vectors.push(v);
            tokens += n;
        }
        Ok((loaded.name.clone(), vectors, tokens))
    })
    .await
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
            inner.install(slot, Loaded { name, engine: Box::new(engine) });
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
mod tests;
