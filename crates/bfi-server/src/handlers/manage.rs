//! The management routes that change the store: `/api/pull` and `/api/delete`. They work
//! only behind `--allow-model-writes` with an API key on a loopback bind
//! ([`crate::check_model_writes`], checked again here for an AppState built without
//! `serve`); otherwise they are a 403 and the store is never touched. One mutation runs at
//! a time ([`WritePermit`]): a second is a 409. The download and the removal are
//! `bfi_store`'s — the code `bfi pull` and `bfi rm` run — on the blocking pool. A download
//! never holds the engine; a removal does, so no model is loaded while its files go. A client
//! that leaves stops its pull ([`Cancel`]): the download never completes detached, what it
//! fetched stays as a resumable partial, and the permit is released when the worker stops.

use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bfi_runtime::{list_models_in, AliasMap, InstalledModel};
use bfi_store::hf::{self, Cancel, ModelSpec, Progress, RemoteFile};
use bfi_store::{find_in_store, Found, StoreError};
use serde_json::json;

use super::models::{alias_of, required_name};
use super::requests::ModelNameRequest;
use super::{Answer, ApiError};
use crate::{AppState, Inner, Loaded};

/// The most one pull downloads: far past any model this engine runs, so a name that
/// resolves to more is refused before a byte moves.
pub(crate) const MAX_PULL_BYTES: u64 = 256 << 30;

/// How long a delete waits for the engine: a generation lets go of it just after its client
/// has the end of the answer, and a delete sent right then is not refused for that.
const ENGINE_PATIENCE: Duration = Duration::from_millis(250);

pub async fn api_pull(State(state): State<AppState>, Json(req): Json<ModelNameRequest>) -> Answer {
    let name = required_name(&req)?;
    writes_enabled(&state)?;
    let named = alias_of(&state, &name).await?.unwrap_or(name);
    let spec = hf::parse_spec(&named, &AliasMap::new());
    // Nothing else becomes a folder's name in the store, or a part of a request to the Hub.
    if !hf::is_repo_id(&spec.repo) {
        return Err(ApiError::BadRequest(format!("pull expects a Hugging Face repo[:quant] (org/name) or an alias of one, got {named}")));
    }
    let permit = WritePermit::begin(&state.inner)
        .ok_or_else(|| ApiError::Conflict("a model write is already running; wait for it to finish".into()))?;
    let files = resolve_files(&state, &spec).await?;
    let total = checked_total(&spec, &files)?;
    let verified = hf::all_have_digests(&files);
    if req.wants_stream() {
        return Ok(pull_streamed(&state, permit, spec, files, total, verified));
    }
    let store = state.store_dir();
    let cancel = Cancel::new();
    let worker_cancel = cancel.clone();
    let worker = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        hf::pull_into_watching(&store, &spec, &files, &worker_cancel, |_| {})
    });
    // Dropped with this future (the client went away), the guard stops the download: the
    // worker leaves a resumable partial and releases the permit when it ends — a pull is
    // never detached to finish on its own.
    let _stop = CancelOnDrop(cancel);
    worker.await?.map_err(store_error)?;
    Ok(Json(json!({ "status": "success", "verified": verified })).into_response())
}

pub async fn api_delete(State(state): State<AppState>, Json(req): Json<ModelNameRequest>) -> Answer {
    let name = required_name(&req)?;
    writes_enabled(&state)?;
    let permit = WritePermit::begin(&state.inner)
        .ok_or_else(|| ApiError::Conflict("a model write is already running; wait for it to finish".into()))?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        remove(&state, &name)
    })
    .await??;
    Ok(Json(json!({ "status": "success" })).into_response())
}

/// Remove the model `name` from the store. The engine is held throughout, so none is loaded
/// from files that are going; one that is loading or generating makes it a 409. The loaded
/// model is unloaded when it is the one removed (Windows keeps the files of a loaded one),
/// and only once nothing else refuses the removal.
fn remove(state: &AppState, name: &str) -> Result<(), ApiError> {
    let mut slot = state
        .inner
        .engine
        .try_lock_for(ENGINE_PATIENCE)
        .ok_or_else(|| ApiError::Conflict(format!("a model is loading or generating; delete '{name}' once it is done")))?;
    let store = state.store_dir();
    let found = find_in_store(&store, name).map_err(store_error)?;
    // A store that cannot be listed may have an adapter over it: nothing goes then.
    let installed = list_models_in(&store).map_err(store_error)?;
    refuse_base_with_dependents(&installed, &found, name)?;
    if slot.as_ref().is_some_and(|loaded| is_loaded_from(loaded, &found)) {
        state.inner.evict(&mut slot, None);
    }
    found.remove().map_err(store_error)?;
    Ok(())
}

/// Whether `loaded` uses a file of `found`, whatever name it was loaded by.
fn is_loaded_from(loaded: &Loaded, found: &Found) -> bool {
    loaded.source.as_ref().is_some_and(|source| source.paths().any(|file| found.holds(file)))
}

/// The management gate, checked in the handler too (an AppState may be built without
/// [`crate::check_model_writes`]): writes need the flag AND an API key AND a loopback
/// host, all three as the bind-time check requires.
fn writes_enabled(state: &AppState) -> Result<(), ApiError> {
    if state.inner.allow_model_writes && state.inner.api_key.is_some() && crate::is_loopback_host(&state.inner.host) {
        return Ok(());
    }
    Err(ApiError::Forbidden("model writes are disabled: start the server with --allow-model-writes and --auth on a loopback bind".into()))
}

/// One store mutation per server: held from the request's start to the mutation's end, on
/// whichever thread that is. A second pull or delete meanwhile is a 409, never queued; the
/// per-file pull locks still keep another bfi process out of the same file.
struct WritePermit(Arc<Inner>);

impl WritePermit {
    fn begin(inner: &Arc<Inner>) -> Option<Self> {
        inner.write_active.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).ok()?;
        Some(Self(Arc::clone(inner)))
    }
}

impl Drop for WritePermit {
    fn drop(&mut self) {
        self.0.write_active.store(false, Ordering::Release);
    }
}

/// Cancels the pull it guards when dropped: a handler future dropped for a client that
/// went away stops its download instead of detaching it. Dropped after the worker ended,
/// the cancel lands on a finished pull and changes nothing.
struct CancelOnDrop(Cancel);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// The files of the model `spec` names, resolved on the blocking pool against the
/// configured endpoint (else `HF_ENDPOINT`, else the Hub).
async fn resolve_files(state: &AppState, spec: &ModelSpec) -> Result<Vec<RemoteFile>, ApiError> {
    let endpoint = state.inner.hf_endpoint.clone();
    let spec = spec.clone();
    tokio::task::spawn_blocking(move || hf::resolve_remote_at(endpoint.as_deref(), &spec))
        .await?
        .map_err(store_error)
}

/// The pull's total size, or why it is refused: this server pulls only files whose size the
/// Hub reported (a pull of unknown size could pass any cap), at most [`MAX_PULL_BYTES`] in
/// all.
fn checked_total(spec: &ModelSpec, files: &[RemoteFile]) -> Result<u64, ApiError> {
    let mut total = 0u64;
    for file in files {
        let size = file.size.ok_or_else(|| {
            ApiError::Upstream(format!("the Hub reported no size for {}; this server pulls only files of known size", file.path))
        })?;
        total = total.saturating_add(size);
    }
    if total > MAX_PULL_BYTES {
        return Err(ApiError::Forbidden(format!(
            "model '{}' is {total} bytes, over this server's pull cap of {MAX_PULL_BYTES} bytes; pull it with the bfi CLI",
            spec.repo
        )));
    }
    Ok(total)
}

/// How far a pull is, over all its files.
struct Tally {
    total: u64,
    /// The sizes of the files confirmed.
    confirmed: u64,
    /// The last figure given: a file the server sends again from its start never takes it back.
    given: u64,
}

impl Tally {
    fn new(total: u64) -> Self {
        Self { total, confirmed: 0, given: 0 }
    }

    /// The "downloading" line that reports `progress`.
    fn line(&mut self, progress: &Progress) -> String {
        let (file, completed) = match progress {
            Progress::Received { file, held } => (file, self.confirmed.saturating_add(*held)),
            Progress::Confirmed { file } => {
                self.confirmed = self.confirmed.saturating_add(file.size.unwrap_or(0));
                (file, self.confirmed)
            }
        };
        self.given = self.given.max(completed.min(self.total));
        json!({ "status": format!("downloading {}", file.path), "total": self.total, "completed": self.given }).to_string()
    }
}

/// The pull as an NDJSON stream: "pulling manifest", "downloading" lines with the bytes there
/// so far (as they arrive, and as each file is confirmed), then "success" — or one "error"
/// line. Nothing is scripted: every line after the first reports what the download just did.
fn pull_streamed(state: &AppState, permit: WritePermit, spec: ModelSpec, files: Vec<RemoteFile>, total: u64, verified: bool) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let _ = tx.send(json!({ "status": "pulling manifest" }).to_string());
    let store = state.store_dir();
    let cancel = Cancel::new();
    let worker_cancel = cancel.clone();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut tally = Tally::new(total);
        let outcome = hf::pull_into_watching(&store, &spec, &files, &worker_cancel, |progress| {
            if tx.send(tally.line(&progress)).is_err() {
                // The stream is gone with its client: stop the download, which ends the
                // worker and releases the permit.
                worker_cancel.cancel();
            }
        });
        let last = match outcome {
            Ok(_) => json!({ "status": "success", "total": total, "completed": total, "verified": verified }),
            Err(e) => json!({ "error": format!("{e:#}") }),
        };
        let _ = tx.send(last.to_string());
        // The sender's drop ends the stream.
    });
    Response::builder()
        .header("content-type", "application/x-ndjson")
        .body(Body::from_stream(Ndjson { rx, stop: cancel }))
        .expect("a stream response builds")
}

/// The lines of a streamed pull as a response body. Dropped — the client hung up, or the
/// body was never taken — it cancels the pull, whose worker stops and releases the permit.
struct Ndjson {
    rx: tokio::sync::mpsc::UnboundedReceiver<String>,
    stop: Cancel,
}

impl futures_core::Stream for Ndjson {
    type Item = Result<Vec<u8>, std::convert::Infallible>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.get_mut().rx.poll_recv(cx).map(|line| line.map(|line| Ok(format!("{line}\n").into_bytes())))
    }
}

impl Drop for Ndjson {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

/// What a failed resolve, pull or delete is to the client, by what the store says went wrong;
/// what it does not say (a store that cannot be read or written) is ours (500).
fn store_error(e: anyhow::Error) -> ApiError {
    let text = format!("{e:#}");
    match StoreError::in_chain(&e) {
        Some(StoreError::NotFound(_)) => ApiError::NotFound(text),
        Some(StoreError::Ambiguous(_) | StoreError::Busy(_)) => ApiError::Conflict(text),
        Some(StoreError::NoRoom(_)) => ApiError::NoRoom(text),
        Some(StoreError::Upstream(_)) => ApiError::Upstream(text),
        Some(StoreError::Cancelled(_)) | None => ApiError::Generate(text),
    }
}

/// A base with adapters over it stays, a tenant's or a pulled one: deleting it would strand
/// them.
fn refuse_base_with_dependents(installed: &[InstalledModel], found: &Found, name: &str) -> Result<(), ApiError> {
    let over_it = installed.iter().filter(|m| m.adapter.is_some() && found.holds(&m.path));
    let dependents: Vec<&str> = over_it.map(|m| m.name.as_str()).collect();
    if dependents.is_empty() {
        return Ok(());
    }
    Err(ApiError::Conflict(format!("model '{name}' is the base of {}; delete those first", dependents.join(", "))))
}

#[cfg(test)]
mod tests;
