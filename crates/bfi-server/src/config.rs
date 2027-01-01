//! Server configuration: listen address, auth token, default model, engine options, and
//! their environment overrides.

use std::path::PathBuf;

use bfi_runtime::EngineOptions;
use rand::RngCore;

/// Listen address and optional auth / default model.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Bind host. Default `127.0.0.1`. Do not use `0.0.0.0` unless set explicitly.
    pub host: String,
    /// Bind port. Default `11434` (Ollama-compatible). If taken, the next free port is used.
    pub port: u16,
    /// When `Some`, every route except `/health` requires `Authorization: Bearer <key>`
    /// (or `x-api-key`). Set by `--auth` in the CLI.
    pub api_key: Option<String>,
    /// Prefers this GGUF on first generate if set.
    pub model_path: Option<PathBuf>,
    /// Options every loaded engine gets: prefix-cache byte budget, speculative decode.
    pub engine: EngineOptions,
    /// `/api/pull` and `/api/delete` may change the store. Real writes require this AND an
    /// API key AND a loopback bind, checked before bind ([`check_model_writes`]); without it
    /// the routes answer 403.
    pub allow_model_writes: bool,
    /// The store the server serves and manages; `None` is the default store
    /// (`BFI_MODELS_DIR`, else `~/.builderforce/models`).
    pub models_dir: Option<PathBuf>,
    /// The Hugging Face endpoint pulls resolve against; `None` reads `HF_ENDPOINT`, else
    /// the Hub.
    pub hf_endpoint: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 11434,
            api_key: None,
            model_path: None,
            engine: EngineOptions::default(),
            allow_model_writes: false,
            models_dir: None,
            hf_endpoint: None,
        }
    }
}

impl ServerConfig {
    /// `BFI_HOST` overrides the bind host when set and non-empty; `BFI_ALLOW_MODEL_WRITES`
    /// (`1|true|on`) is `--allow-model-writes`.
    pub fn apply_env(&mut self) {
        let env = std::env::var("BFI_HOST").ok();
        self.host = resolve_host(env.as_deref(), &self.host);
        apply_engine_env(
            &mut self.engine,
            std::env::var("BFI_PREFIX_CACHE_MB").ok().as_deref(),
            std::env::var("BFI_SPEC_LOOKUP").ok().as_deref(),
        );
        if matches!(std::env::var("BFI_ALLOW_MODEL_WRITES").ok().as_deref().map(str::trim), Some("1" | "true" | "on")) {
            self.allow_model_writes = true;
        }
    }

    /// Enable `--auth`: mint a token when none is configured.
    pub fn with_auth(mut self) -> Self {
        if self.api_key.is_none() {
            self.api_key = Some(mint_token());
        }
        self
    }
}

/// Model writes need the explicit opt-in, an API key and a loopback bind, so a plain
/// `bfi serve` never changes the store over HTTP. Checked before the server binds; the
/// routes check the flag and the key again ([`crate::handlers`]), for an AppState built
/// without [`serve`].
pub fn check_model_writes(cfg: &ServerConfig) -> anyhow::Result<()> {
    if !cfg.allow_model_writes {
        return Ok(());
    }
    anyhow::ensure!(
        cfg.api_key.is_some(),
        "--allow-model-writes requires --auth: /api/pull and /api/delete change the store, and must not be open"
    );
    anyhow::ensure!(
        is_loopback_host(&cfg.host),
        "--allow-model-writes binds loopback only, not {}: /api/pull and /api/delete change the store",
        cfg.host
    );
    Ok(())
}

/// Whether `host` binds loopback only: `localhost`, or a loopback IP.
pub fn is_loopback_host(host: &str) -> bool {
    host.trim().eq_ignore_ascii_case("localhost") || host.trim().parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// `BFI_PREFIX_CACHE_MB=<n>` sets the prefix-cache budget; `BFI_SPEC_LOOKUP=1|true|on`
/// turns prompt-lookup speculative decoding on (`0|false|off` turns it off). Unparseable
/// values leave the option as configured.
pub fn apply_engine_env(opts: &mut EngineOptions, cache_mb: Option<&str>, spec: Option<&str>) {
    if let Some(mb) = cache_mb.and_then(|v| v.trim().parse::<usize>().ok()) {
        opts.prefix_cache_bytes = mb.saturating_mul(1 << 20);
    }
    match spec.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "on") => opts.spec_lookup = Some(opts.spec_lookup.unwrap_or_default()),
        Some("0" | "false" | "off") => opts.spec_lookup = None,
        _ => {}
    }
}

/// Host resolution: env wins, then config, then loopback.
pub fn resolve_host(env_host: Option<&str>, cfg_host: &str) -> String {
    if let Some(h) = env_host.map(str::trim).filter(|s| !s.is_empty()) {
        return h.to_string();
    }
    if cfg_host.is_empty() {
        "127.0.0.1".into()
    } else {
        cfg_host.to_string()
    }
}

/// 32-byte hex token, same construction as `bf-context` discovery.
pub fn mint_token() -> String {
    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
