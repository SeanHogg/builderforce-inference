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
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 11434,
            api_key: None,
            model_path: None,
            engine: EngineOptions::default(),
        }
    }
}

impl ServerConfig {
    /// `BFI_HOST` overrides the bind host when set and non-empty.
    pub fn apply_env(&mut self) {
        let env = std::env::var("BFI_HOST").ok();
        self.host = resolve_host(env.as_deref(), &self.host);
        apply_engine_env(
            &mut self.engine,
            std::env::var("BFI_PREFIX_CACHE_MB").ok().as_deref(),
            std::env::var("BFI_SPEC_LOOKUP").ok().as_deref(),
        );
    }

    /// Enable `--auth`: mint a token when none is configured.
    pub fn with_auth(mut self) -> Self {
        if self.api_key.is_none() {
            self.api_key = Some(mint_token());
        }
        self
    }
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
