//! OpenAI / Anthropic / Ollama HTTP API for the bfi engine.
//!
//! Bind with [`serve`] or build a [`router`] for tests (`oneshot` without a socket).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::Arc;

use anyhow::Context;
use axum::middleware;
use axum::routing::{delete, get, post};
use axum::Router;
use parking_lot::{Mutex, RwLock};
use tower_http::cors::CorsLayer;

mod auth;
mod config;
mod discovery;
mod engine_port;
mod handlers;
mod net;
mod streaming;

pub use config::{apply_engine_env, check_model_writes, is_loopback_host, mint_token, resolve_host, ServerConfig};
pub use discovery::{
    discovery_path, publish_discovery, publish_discovery_to, read, withdraw_discovery, Discovery,
    DiscoveryGuard,
};
pub use net::bind_next_free;

use auth::require_api_key;
use bfi_runtime::{DeviceReport, EngineOptions, Experts, OnceReport};
use engine_port::ServeEngine;
use handlers::{
    api_chat, api_delete, api_generate, api_ps, api_pull, api_show, api_tags, api_version, health,
    v1_chat_completions, v1_completions, v1_embeddings, v1_messages, v1_models,
};

pub(crate) struct Loaded {
    pub trace_id: Option<String>,
    pub name: String,
    pub engine: Box<dyn ServeEngine>,
    /// The load time no response has reported yet: the first generation after a load
    /// reports it as `loadMs` and leaves 0 (the model is resident) for the next.
    pub unreported_load_ms: f64,
    /// What it was loaded from; `None` is never shared with another name.
    pub source: Option<handlers::Source>,
    /// Its chat template's failure goes to the server log once.
    pub template_warning: OnceReport,
}

/// What the loaded model reports without its engine.
pub(crate) struct Published {
    pub name: String,
    pub n_ctx: usize,
    /// The device its engine runs on, and why.
    pub device: DeviceReport,
    /// Where its experts are, if it has some. What was read of them is counted as it happens.
    pub experts: Option<Experts>,
    /// The most GPU memory its last run held; `None` when not measured.
    pub vram_bytes: Option<u64>,
}

pub(crate) struct Inner {
    /// Held for a whole generation.
    pub engine: Mutex<Option<Loaded>>,
    /// The loaded model, readable while a generation holds `engine`.
    pub published: RwLock<Option<Published>>,
    /// The name of a model that made room for one that then did not load: what a request that
    /// names none still means.
    pub made_room: Mutex<Option<String>>,
    pub api_key: Option<String>,
    /// The configured bind host; the write routes re-check it is loopback
    /// ([`is_loopback_host`]) for an AppState built without [`serve`]'s bind-time check.
    pub host: String,
    pub model_path: Option<PathBuf>,
    /// Passed to every `Engine::load_with`.
    pub engine_options: EngineOptions,
    /// `--allow-model-writes`: the pull/delete routes may change the store (with an API key).
    pub allow_model_writes: bool,
    /// The configured store; `None` is the default (`BFI_MODELS_DIR`, else the per-user one).
    pub models_dir: Option<PathBuf>,
    /// The endpoint pulls resolve against; `None` reads `HF_ENDPOINT`, else the Hub.
    pub hf_endpoint: Option<String>,
    /// One store mutation at a time (`/api/pull`, `/api/delete`): a second is a 409.
    pub write_active: AtomicBool,
    /// Model loads in flight (the `LoadGuard` of `handlers::engine`): a delete is a 409
    /// while one runs, never racing the publish.
    pub load_in_flight: AtomicUsize,
}

impl Inner {
    /// Put `loaded` in the engine slot (whose lock the caller holds) and publish it.
    pub(crate) fn install(&self, slot: &mut Option<Loaded>, loaded: Loaded) {
        *self.published.write() = Some(Published {
            name: loaded.name.clone(),
            n_ctx: loaded.engine.n_ctx(),
            device: loaded.engine.device_report().clone(),
            experts: loaded.engine.experts(),
            vram_bytes: None,
        });
        *self.made_room.lock() = None;
        *slot = Some(loaded);
    }

    /// Publish what the last run on `loaded` measured (the caller holds the engine).
    pub(crate) fn publish_usage(&self, loaded: &Loaded) {
        if let Some(published) = self.published.write().as_mut() {
            published.vram_bytes = loaded.engine.last_device_usage().gpu_peak_bytes;
        }
    }

    /// Drop the engine in the slot (whose lock the caller holds), and what is published of it.
    /// `made_room`: its name, when it is only in the way of another model.
    pub(crate) fn evict(&self, slot: &mut Option<Loaded>, made_room: Option<String>) {
        *self.published.write() = None;
        *self.made_room.lock() = made_room;
        *slot = None;
    }
}

/// Shared server state. Clone is cheap (`Arc`).
#[derive(Clone)]
pub struct AppState {
    pub(crate) inner: Arc<Inner>,
}

impl AppState {
    pub fn new(cfg: ServerConfig) -> Self {
        Self {
            inner: Arc::new(Inner {
                engine: Mutex::new(None),
                published: RwLock::new(None),
                made_room: Mutex::new(None),
                api_key: cfg.api_key,
                host: cfg.host,
                model_path: cfg.model_path,
                engine_options: cfg.engine,
                allow_model_writes: cfg.allow_model_writes,
                models_dir: cfg.models_dir,
                hf_endpoint: cfg.hf_endpoint,
                write_active: AtomicBool::new(false),
                load_in_flight: AtomicUsize::new(0),
            }),
        }
    }

    pub(crate) fn api_key(&self) -> Option<&str> {
        self.inner.api_key.as_deref()
    }

    /// The store this server serves and manages: the configured one, else the default.
    pub(crate) fn store_dir(&self) -> PathBuf {
        self.inner.models_dir.clone().unwrap_or_else(bfi_runtime::models_dir)
    }
}

/// Bind and serve. Returns when the server stops.
///
/// Writes `~/.builderforce/bfi.json` (`{port, pid, version, token}`) after the
/// chosen address is known. `BFI_HOST` overrides the host.
pub async fn serve(cfg: ServerConfig) -> anyhow::Result<()> {
    serve_with_ready(cfg, |_, _| {}).await
}

/// [`serve`], calling `on_ready` once the socket is bound and `bfi.json` is written.
///
/// `on_ready` gets the bound address and the record just written, so a caller that
/// prints the port prints the one clients will find (the requested port may have
/// been taken and walked past).
pub async fn serve_with_ready(
    cfg: ServerConfig,
    on_ready: impl FnOnce(SocketAddr, &Discovery),
) -> anyhow::Result<()> {
    serve_at(cfg, discovery_path(), on_ready).await
}

pub(crate) async fn serve_at(
    mut cfg: ServerConfig,
    discovery_file: PathBuf,
    on_ready: impl FnOnce(SocketAddr, &Discovery),
) -> anyhow::Result<()> {
    cfg.apply_env();
    // Found out at the first load instead, a client would only see "no model loaded".
    bfi_runtime::check_backend_env()?;
    bfi_runtime::check_expert_memory_env()?;
    // Writes misconfigured (no key, or off loopback) fail here, never after a client was served.
    check_model_writes(&cfg)?;
    let host = resolve_host(None, &cfg.host);
    let (listener, addr) = bind_next_free(&host, cfg.port).await?;
    let token = cfg.api_key.clone().unwrap_or_default();
    let discovery = publish_discovery_to(&discovery_file, addr.port(), &token)?;
    let guard = DiscoveryGuard::at(discovery_file, discovery);
    on_ready(addr, &guard.discovery);
    let app = router(AppState::new(cfg));
    axum::serve(listener, app).await.context("server")?;
    Ok(())
}

/// Build the axum Router so tests can use oneshot without bind.
pub fn router(state: AppState) -> Router {
    let protected = Router::new()
        .route("/v1/models", get(v1_models))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/v1/completions", post(v1_completions))
        .route("/v1/embeddings", post(v1_embeddings))
        .route("/v1/messages", post(v1_messages))
        .route("/api/version", get(api_version))
        .route("/api/tags", get(api_tags))
        .route("/api/ps", get(api_ps))
        .route("/api/show", post(api_show))
        .route("/api/pull", post(api_pull))
        .route("/api/delete", delete(api_delete))
        .route("/api/chat", post(api_chat))
        .route("/api/generate", post(api_generate))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            require_api_key,
        ));

    Router::new()
        .route("/health", get(health))
        .merge(protected)
        .layer(CorsLayer::permissive())
        .with_state(state)
}

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod serve_tests;
