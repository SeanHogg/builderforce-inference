//! The management routes that change the store: `/api/pull` and `/api/delete`. They work
//! only behind `--allow-model-writes` with an API key on a loopback bind
//! ([`crate::check_model_writes`], checked again here for an AppState built without
//! `serve`); otherwise they are a 403 and the store is never touched. One mutation runs at
//! a time ([`WritePermit`]): a second is a 409. The download and the removal are
//! `bfi_store`'s — the code `bfi pull` and `bfi rm` run — on the blocking pool, never
//! holding the generation lock. A client that leaves stops its pull ([`Cancel`]): the
//! download never completes detached, what it fetched stays as a resumable partial, and
//! the permit is released when the worker actually stops.

use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::Body;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bfi_runtime::manifest::tenant_artifact_id;
use bfi_store::hf::{self, Cancel, ModelSpec, RemoteFile};
use serde_json::json;

use super::models::required_name;
use super::requests::ModelNameRequest;
use super::{Answer, ApiError};
use crate::{AppState, Inner};

/// The most one pull downloads: far past any model this engine runs, so a name that
/// resolves to more is refused before a byte moves.
pub(crate) const MAX_PULL_BYTES: u64 = 256 << 30;

pub async fn api_pull(State(state): State<AppState>, Json(req): Json<ModelNameRequest>) -> Answer {
    let name = required_name(&req)?;
    writes_enabled(&state)?;
    let spec = hf::parse_spec(&name, &bfi_runtime::reported_aliases());
    if hf::looks_like_path(&spec.repo) {
        return Err(ApiError::BadRequest(format!("pull expects a Hugging Face repo[:quant] or alias, got {}", spec.repo)));
    }
    // A repo is `org/name`, never a path in disguise: `/` is its only separator and `..`
    // no part of it — on Windows a `\` or a `..` in its store folder's name would reach
    // outside the store.
    if spec.repo.contains('\\') || spec.repo.split('/').any(|part| part == "..") {
        return Err(ApiError::BadRequest(format!("pull expects a Hugging Face repo[:quant], not a path, got {}", spec.repo)));
    }
    let permit = WritePermit::begin(&state.inner)
        .ok_or_else(|| ApiError::Conflict("a model write is already running; wait for it to finish".into()))?;
    let files = resolve_files(&state, &spec).await?;
    let total = checked_total(&spec, &files)?;
    let verified = verified(&files);
    if req.wants_stream() {
        return Ok(pull_streamed(&state, permit, spec, files, total, verified));
    }
    let store = state.store_dir();
    let cancel = Cancel::new();
    let worker_cancel = cancel.clone();
    let worker = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        hf::pull_into_cancelling(&store, &spec, &files, &worker_cancel, |_| {})
    });
    // Dropped with this future (the client went away), the guard stops the download: the
    // worker leaves a resumable partial and releases the permit when it ends — a pull is
    // never detached to finish on its own.
    let _stop = CancelOnDrop(cancel);
    worker.await?.map_err(pull_error)?;
    Ok(Json(json!({ "status": "success", "verified": verified })).into_response())
}

pub async fn api_delete(State(state): State<AppState>, Json(req): Json<ModelNameRequest>) -> Answer {
    let name = required_name(&req)?;
    writes_enabled(&state)?;
    let permit = WritePermit::begin(&state.inner)
        .ok_or_else(|| ApiError::Conflict("a model write is already running; wait for it to finish".into()))?;
    // Never deleted from under a load coming up or a running engine; both are readable
    // while a generation holds the engine, so this never waits on one.
    if state.inner.load_in_flight.load(Ordering::Relaxed) != 0 {
        return Err(ApiError::Conflict(format!("a model is loading; delete of model '{name}' waits for it to finish")));
    }
    if state.inner.published.read().is_some() {
        return Err(ApiError::Conflict(format!("a model is loaded; delete of model '{name}' waits for it to be unloaded")));
    }
    let store = state.store_dir();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        refuse_base_with_dependents(&store, &name)?;
        bfi_store::remove_from_store(&store, &name).map_err(delete_error)
    })
    .await??;
    Ok(Json(json!({ "status": "success" })).into_response())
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
/// configured endpoint (else `HF_ENDPOINT`, else the Hub). The Hub's failure is a 502; a
/// repo without such a GGUF a 404.
async fn resolve_files(state: &AppState, spec: &ModelSpec) -> Result<Vec<RemoteFile>, ApiError> {
    let endpoint = state.inner.hf_endpoint.clone();
    let spec = spec.clone();
    tokio::task::spawn_blocking(move || hf::resolve_remote_at(endpoint.as_deref(), &spec))
        .await?
        .map_err(|e| {
            let text = format!("{e:#}");
            if text.contains("no GGUF matching") { ApiError::NotFound(text) } else { ApiError::Upstream(text) }
        })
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

/// Whether every file's bytes are checked against the sha256 the Hub's listing gave, as the
/// success answer says: never "verified" for bytes no trusted digest covered.
fn verified(files: &[RemoteFile]) -> bool {
    files.iter().all(|f| f.sha256.is_some())
}

/// The pull as an NDJSON stream: "pulling manifest", one "downloading" line per file as it
/// is confirmed (real totals; file-level progress), then "success" — or one "error" line.
/// Nothing is scripted: every line after the first reports what the download just did.
fn pull_streamed(state: &AppState, permit: WritePermit, spec: ModelSpec, files: Vec<RemoteFile>, total: u64, verified: bool) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let _ = tx.send(json!({ "status": "pulling manifest" }).to_string());
    let store = state.store_dir();
    let cancel = Cancel::new();
    let worker_cancel = cancel.clone();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut completed = 0u64;
        let outcome = hf::pull_into_cancelling(&store, &spec, &files, &worker_cancel, |file| {
            completed = completed.saturating_add(file.size.unwrap_or(0));
            if tx.send(json!({ "status": format!("downloading {}", file.path), "total": total, "completed": completed }).to_string()).is_err() {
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

/// What a failed pull is to the client: bytes that failed their check or never came whole
/// are the upstream's (502); anything local (a full disk, a store that cannot be written)
/// is ours (500). Either way nothing was published as a model.
fn pull_error(e: anyhow::Error) -> ApiError {
    let text = format!("{e:#}");
    let upstream = ["sha256 mismatch", "Hugging Face", "download ", "pull again to resume"];
    if upstream.iter().any(|m| text.contains(m)) { ApiError::Upstream(text) } else { ApiError::Generate(text) }
}

/// What a failed delete is to the client: no such model a 404, a name that is more than one
/// model's a 409 (none is removed), anything else ours (500).
fn delete_error(e: anyhow::Error) -> ApiError {
    let text = format!("{e:#}");
    if text.contains("not found") {
        ApiError::NotFound(text)
    } else if text.contains("models in the store are named") {
        ApiError::Conflict(text)
    } else {
        ApiError::Generate(text)
    }
}

/// A tenant base with adapters over it stays: deleting it would strand them. A `name` that
/// is no `tenant/<id>` cannot be a base.
fn refuse_base_with_dependents(store: &Path, name: &str) -> Result<(), ApiError> {
    let Some(base) = tenant_artifact_id(name) else { return Ok(()) };
    let dependents: Vec<String> = super::engine::installed_in(store)
        .into_iter()
        .filter(|m| m.provenance.as_ref().is_some_and(|p| p.manifest.adapter_of.as_deref() == Some(base)))
        .map(|m| m.name)
        .collect();
    if dependents.is_empty() {
        return Ok(());
    }
    Err(ApiError::Conflict(format!("model '{name}' is the base of {}; delete those first", dependents.join(", "))))
}

#[cfg(test)]
mod tests;
