//! The loaded engine: loading it on demand, whole completions and embeddings on a
//! blocking thread, and the error a request gets when that fails.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use bfi_runtime::serve_metrics::timed_load;

mod source;
mod spans;
pub(crate) use source::Source;
use bfi_runtime::manifest::{is_tenant_dir_name, tenant_artifact_id};
use bfi_runtime::{
    list_models_in, models_dir, scan_store, EmbedRefusal, EngineOptions, InstalledModel, LoraError, OnceReport, PromptError, SampleParams, StoreRefusal,
    StoreScan, TokenEvent, Unresolved, BASE_MISSING_HINT,
};

use crate::engine_port::{stop_if, ServeEngine};
use crate::streaming::{Prompt, Usage};
use crate::{AppState, Inner, Loaded};

/// nginx's "client closed request": nobody is left to read it.
const CLIENT_CLOSED_REQUEST: u16 = 499;

#[derive(Debug)]
pub(crate) enum ApiError {
    /// The request itself is wrong (400).
    BadRequest(String),
    /// What the request names does not exist (404).
    NotFound(String),
    NoModel,
    /// The model names a LoRA adapter that cannot be applied over its base (422):
    /// `adapter_refused: <refusal>`, the message `bfi-engine` gives the same refusal.
    AdapterRefused(String),
    /// The loaded file cannot be embedded with (422): `embedding_refused: <why>`, the message
    /// `bfi-engine` gives the same refusal. It still chats.
    EmbeddingRefused(String),
    /// The model is an adapter whose base GGUF is not installed (503: a download away):
    /// exactly `adapter_base_missing: <base ref>`, the leading code the TS hosts read
    /// (`bfiErrors.ts`) to offer the base's download.
    BaseMissing(String),
    Generate(String),
    /// The client left before the engine was free; nothing was generated.
    ClientGone,
}

impl ApiError {
    /// The error text a client sees.
    pub(crate) fn message(&self) -> String {
        match self {
            ApiError::NoModel => "no model loaded".into(),
            ApiError::BadRequest(msg)
            | ApiError::NotFound(msg)
            | ApiError::AdapterRefused(msg)
            | ApiError::EmbeddingRefused(msg)
            | ApiError::BaseMissing(msg)
            | ApiError::Generate(msg) => msg.clone(),
            ApiError::ClientGone => "client closed the request".into(),
        }
    }

    fn status(&self) -> StatusCode {
        match self {
            ApiError::BadRequest(_) => StatusCode::BAD_REQUEST,
            ApiError::NotFound(_) => StatusCode::NOT_FOUND,
            ApiError::NoModel | ApiError::BaseMissing(_) => StatusCode::SERVICE_UNAVAILABLE,
            ApiError::AdapterRefused(_) | ApiError::EmbeddingRefused(_) => StatusCode::UNPROCESSABLE_ENTITY,
            ApiError::Generate(_) => StatusCode::INTERNAL_SERVER_ERROR,
            ApiError::ClientGone => StatusCode::from_u16(CLIENT_CLOSED_REQUEST).expect("499 is in 100..=999"),
        }
    }
}

/// A prompt the engine refuses ([`PromptError`]) is the request's fault, a file it does not embed
/// with ([`EmbedRefusal`]) the model's, anything else ours.
impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        if let Some(refusal) = EmbedRefusal::in_chain(&e) {
            return ApiError::EmbeddingRefused(refusal.to_string());
        }
        let refused = e.downcast_ref::<PromptError>().map(|p| ApiError::BadRequest(p.to_string()));
        refused.unwrap_or_else(|| ApiError::Generate(e.to_string()))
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
        let prompt = loaded.render(&prompt)?;
        let (text, usage) = loaded.timed(|engine, clock| {
            engine.generate_events(&prompt, params, &mut |ev| {
                if matches!(ev, TokenEvent::Token(_)) {
                    clock.mark_token();
                }
                gone.flow()
            })
        })?;
        Ok(Generated { name: loaded.name.clone(), text, usage })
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
    ensure_loaded_by(slot, inner, model, resolve_model, |path, options| {
        timed_load(path, options).map(|(engine, load_ms)| (Box::new(engine) as Box<dyn ServeEngine>, load_ms))
    })
}

/// [`ensure_loaded`] over `resolve` ([`resolve_model`]) and `load` ([`timed_load`]). A name
/// the engine does not answer to is resolved; one that comes to the file and adapter already
/// loaded keeps the engine ([`Loaded::keep_for`]).
fn ensure_loaded_by(
    slot: &mut Option<Loaded>,
    inner: &Inner,
    model: &str,
    resolve: impl FnOnce(&str, &EngineOptions) -> Result<ToLoad, ApiError>,
    load: impl FnOnce(&Path, EngineOptions) -> anyhow::Result<(Box<dyn ServeEngine>, f64)>,
) -> Result<(), ApiError> {
    let configured = inner.model_path.as_deref();
    if slot.as_ref().is_some_and(|loaded| configured.is_some() || model.is_empty() || loaded.answers_to(model)) {
        return Ok(());
    }

    let (path, options, trace_id) = match configured {
        Some(p) => (p.to_path_buf(), inner.engine_options.clone(), None),
        None if !model.is_empty() => resolve(model, &named_model_options(&inner.engine_options))?,
        None => return Err(ApiError::NoModel),
    };
    let source = Source::of(model, &path, options.lora_adapter.as_ref());
    if slot.as_mut().is_some_and(|loaded| loaded.keep_for(model, source.as_ref())) {
        return Ok(());
    }

    let start = std::time::Instant::now();
    match load(&path, options) {
        Ok((engine, load_ms)) => {
            let name = if model.is_empty() {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("default")
                    .to_string()
            } else {
                model.to_string()
            };
            inner.install(slot, Loaded { trace_id, name, engine, unreported_load_ms: load_ms, source, template_warning: OnceReport::default() });
            Ok(())
        }
        Err(e) => {
            if let Some(trace) = trace_id.as_deref() {
                spans::load_failed(trace, model, start.elapsed());
            }
            Err(load_error(&path, &e))
        }
    }
}

/// The options a model a REQUEST names loads under: the serve options without the
/// serve-level adapter, which is for the served default model only. The named model then
/// takes its own (a tenant manifest's) by the one precedence rule,
/// `InstalledModel::engine_options`.
fn named_model_options(serve: &EngineOptions) -> EngineOptions {
    EngineOptions { lora_adapter: None, ..serve.clone() }
}

/// What a request gets when its model fails to load: a refused LoRA adapter is a 422
/// `adapter_refused:` (the one classification, [`LoraError::in_chain`]); anything else
/// stays "no model loaded", with the cause written to the server log.
fn load_error(path: &std::path::Path, e: &anyhow::Error) -> ApiError {
    match LoraError::in_chain(e) {
        Some(refusal) => ApiError::AdapterRefused(refusal.refused_message()),
        None => {
            eprintln!("bfi serve: load {}: {e:#}", path.display());
            ApiError::NoModel
        }
    }
}

/// What a name resolves to: its GGUF, the options it loads under, its journey trace.
type ToLoad = (PathBuf, EngineOptions, Option<String>);

/// The GGUF `name` loads and the options it loads under, from the store's one scan. A scan
/// that fails is written to the server log (as [`load_error`] does) and reads as empty.
fn resolve_model(name: &str, options: &EngineOptions) -> Result<ToLoad, ApiError> {
    let scan = scan_store(&models_dir()).unwrap_or_else(|e| {
        eprintln!("bfi serve: scan {}: {e:#}", models_dir().display());
        StoreScan::default()
    });
    resolve_in(&scan, name, options)
}

/// [`resolve_in_at`] in the store, [`models_dir`].
fn resolve_in(scan: &StoreScan, name: &str, options: &EngineOptions) -> Result<ToLoad, ApiError> {
    resolve_in_at(scan, &models_dir(), name, options)
}

/// [`resolve_model`] over `scan` of the store `store`, for a model a REQUEST names: the
/// store-only resolution ([`StoreScan::resolve_in_store`]: never the server's working
/// directory, never a file outside `store` or under its `tenant/`), after
/// [`request_name_problem`]. A tenant model the store refused is answered with its refusal
/// ([`refused_model`]); a name under `tenant/` the store does not serve is a 404, never a
/// file of an artifact loaded by its path; any other name that resolves to nothing is "no
/// model loaded", logged, and never loaded. (`bfi run` keeps loading an explicit local
/// file path: that is the operator's own.)
fn resolve_in_at(scan: &StoreScan, store: &Path, name: &str, options: &EngineOptions) -> Result<ToLoad, ApiError> {
    if let Some(problem) = request_name_problem(name) {
        return Err(ApiError::BadRequest(format!("model '{name}' {problem}")));
    }
    let not_found = || ApiError::NotFound(format!("model '{name}' not found"));
    // Only the exact `tenant/<id>` spelling names a tenant model; `Tenant/...`, `tenant./...`
    // or `tenant\...` would reach the same folder as a plain path.
    if reaches_tenant(name) && tenant_artifact_id(name).is_none() {
        return Err(not_found());
    }
    match scan.resolve_in_store(store, name) {
        Ok(model) => {
            let trace = model.trace_id.clone().or_else(|| tenant_artifact_id(name).map(|_| spans::new_trace()));
            Ok((model.path.clone(), model.engine_options(options), trace))
        }
        Err(Unresolved::Refused(refusal)) => Err(refused_model(&refusal)),
        Err(Unresolved::NotFound(_)) if reaches_tenant(name) => Err(not_found()),
        Err(Unresolved::NotFound(path)) => {
            eprintln!("bfi serve: model '{name}' is not in the store (no file at {})", path.display());
            Err(ApiError::NoModel)
        }
    }
}

/// Why a request's model name may not be read as a path, or `None` when it is a store
/// name: it is absolute (a root or a drive), or has a `.` or `..` component (which could
/// step out of the store, or round the `tenant/` rule as `./tenant/...`).
fn request_name_problem(name: &str) -> Option<&'static str> {
    use std::path::Component;
    let path = std::path::Path::new(name);
    if path.has_root() || path.components().any(|c| matches!(c, Component::Prefix(_) | Component::RootDir)) {
        return Some("is an absolute path; a request names a store model");
    }
    // `components()` drops interior `.`; the raw segments are checked so none slips by.
    if name.split(['/', '\\']).any(|s| s == "." || s == "..") {
        return Some("has a `.` or `..` path segment; a request names a store model");
    }
    None
}

/// Whether `name` names something under the store's `tenant/`: its first segment passes
/// [`is_tenant_dir_name`] (any case, and trailing dots or spaces, which Windows drops, so
/// `Tenant`, `tenant.` and `tenant ` all open that folder there). Only a served tenant model
/// loads from there.
fn reaches_tenant(name: &str) -> bool {
    name.split(['/', '\\']).next().is_some_and(is_tenant_dir_name)
}

/// What a request naming a refused tenant model gets: an adapter whose base is not
/// installed is a 503 whose message is exactly `adapter_base_missing: <base ref>`
/// (`bfiErrors.ts` reads the leading code: base missing → 503 and a download offer, while
/// `adapter_refused` → 422; the hint goes to the server log); any other refusal stays "no
/// model loaded", with the reason written to the server log.
fn refused_model(refusal: &StoreRefusal) -> ApiError {
    match refusal.adapter_refusal() {
        Some(e) => {
            // The hint stays in the log: the message is exactly the code and the base ref.
            eprintln!("bfi serve: {}: {BASE_MISSING_HINT}", refusal.path.display());
            ApiError::BaseMissing(e.to_string())
        }
        None => {
            eprintln!("bfi serve: not served: {} ({})", refusal.path.display(), refusal.reason);
            ApiError::NoModel
        }
    }
}

/// The store's models ([`installed_in`] the store, [`models_dir`]).
pub(super) fn installed() -> Vec<InstalledModel> {
    installed_in(&models_dir())
}

/// The models of the store at `dir`; a scan that fails is written to the server log and
/// lists nothing.
pub(super) fn installed_in(dir: &Path) -> Vec<InstalledModel> {
    list_models_in(dir).unwrap_or_else(|e| {
        eprintln!("bfi serve: scan {}: {e:#}", dir.display());
        Vec::new()
    })
}

pub(crate) fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests;
