//! Command implementations dispatched from clap.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use bfi_runtime::serve_metrics::load_lines;
use bfi_runtime::{models_dir, reported_aliases, scan_store, Engine, EngineOptions, LoraDir, LoraError, SpecDraft, SpecLookup};
use bfi_server::ServerConfig;

use crate::cli::{Commands, EngineFlags};
use crate::fit::{self, cpu_budget_bytes, ESTIMATE_DEVICE};
use crate::hf::{self, parse_spec};
use crate::ollama::{self, ollama_models_dir};
use crate::store::{ls_lines, ls_refusal_line, remove_from_store};

pub fn dispatch(cmd: Commands) -> Result<()> {
    if let Commands::Run { engine, .. }
    | Commands::Serve { engine, .. }
    | Commands::Bench { engine, .. }
    | Commands::BenchAgent { engine, .. } = &cmd
    {
        check_reprobe(engine, bfi_core::fastest_from_env())?;
    }
    match cmd {
        Commands::Pull { spec } => cmd_pull(&spec),
        Commands::Run { model, prompt, engine, metrics_json, raw } => {
            crate::run::run(&model, prompt.as_deref(), &engine, metrics_json, raw)
        }
        Commands::Serve {
            port,
            auth,
            models_dir,
            allow_model_writes,
            engine,
        } => cmd_serve(port, auth, models_dir, allow_model_writes, &engine),
        Commands::Ps { port } => crate::ps::run(port),
        Commands::Fit { model, ctx, json, draft_model } => cmd_fit(&model, ctx, json, draft_model.as_deref()),
        Commands::Rm { model } => cmd_rm(&model),
        Commands::Ls => cmd_ls(),
        Commands::Verify { model } => crate::verify::run(&model),
        Commands::Tune { model } => crate::tune::run(&model),
        Commands::Bench { model, pp, tg, engine, metrics_json } => crate::bench::run(&model, pp, tg, &engine, metrics_json),
        Commands::BenchAgent { model, prefix_tokens, turns, gen, only, dump_prompts, engine } => {
            crate::bench_agent::run(crate::bench_agent::AgentBench {
                model,
                prefix_tokens,
                turns,
                gen,
                only,
                dump_prompts,
                engine,
            })
        }
        Commands::BenchKernel {
            gguf,
            n_out,
            n_in,
            iters,
            dtype,
            tokens,
            prefill,
        } => crate::bench_kernel::run(crate::bench_kernel::KernelBench {
            gguf,
            n_out,
            n_in,
            iters,
            dtype,
            tokens,
            prefill,
        }),
        Commands::ImportOllama { ollama_dir } => cmd_import_ollama(ollama_dir),
    }
}

fn cmd_pull(spec_raw: &str) -> Result<()> {
    let spec = parse_spec(spec_raw, &reported_aliases());
    if hf::looks_like_path(&spec.repo) || !hf::is_repo_id(&spec.repo) {
        bail!("pull expects a Hugging Face repo[:quant] (org/name) or alias, got {}", spec.repo);
    }
    let files = hf::resolve_remote(&spec)?;
    let path = hf::pull_into(&models_dir(), &spec, &files)?;
    println!("pulled {}", path.display());
    if !hf::all_have_digests(&files) {
        eprintln!("bfi pull: not verified: Hugging Face gives no sha256 for every file of this model");
    }
    Ok(())
}

/// `--reprobe` where nothing is ever measured is refused, never silently ignored.
fn check_reprobe(flags: &EngineFlags, fastest: bool) -> Result<()> {
    if flags.reprobe && !fastest {
        bail!("--reprobe measures the CPU and the GPU again, and only BFI_BACKEND=fastest measures them");
    }
    Ok(())
}

/// Clap flags → engine options (unset flags keep the engine defaults).
pub(crate) fn engine_options(flags: &EngineFlags) -> EngineOptions {
    let mut opts = EngineOptions {
        lora_adapter: flags.adapter.as_ref().map(LoraDir::new),
        reprobe: flags.reprobe,
        ..EngineOptions::default()
    };
    if flags.spec_lookup {
        opts.spec_lookup = Some(SpecLookup { draft_len: flags.draft_len.max(1), ..SpecLookup::default() });
    }
    if let Some(path) = &flags.draft_model {
        // `--draft-len 0` loads the draft but decodes without it.
        opts.spec_draft = Some(SpecDraft { path: path.clone(), draft_len: flags.draft_len });
    }
    if let Some(mb) = flags.prefix_cache_mb {
        opts.prefix_cache_bytes = mb.saturating_mul(1 << 20);
    }
    opts
}

/// A failed load as `bfi run|bench|bench-agent` report it: a refused LoRA adapter is
/// `adapter_refused: <refusal>`, the message `bfi serve` answers it with (the one
/// classification, [`LoraError::in_chain`]); anything else keeps its cause, under
/// `load <path>`.
pub(crate) fn load_error(path: &Path, e: anyhow::Error) -> anyhow::Error {
    match LoraError::in_chain(&e).map(LoraError::refused_message) {
        Some(refused) => anyhow!(refused),
        None => e.context(format!("load {}", path.display())),
    }
}

/// Say on stderr, each line led by `who`, which device `engine` runs on and why, what is off
/// there, and where its experts are.
pub(crate) fn report_device(who: &str, engine: &Engine) {
    for line in load_lines(engine) {
        eprintln!("{who}: {line}");
    }
}

fn cmd_serve(port: u16, auth: bool, models_dir: Option<PathBuf>, allow_model_writes: bool, flags: &EngineFlags) -> Result<()> {
    let engine = serve_options(flags)?;
    if allow_model_writes && !auth {
        bail!("bfi serve --allow-model-writes requires --auth: /api/pull and /api/delete change the store, and must not be open");
    }
    if let Some(dir) = &models_dir {
        std::env::set_var("BFI_MODELS_DIR", dir);
    }
    let api_key = if auth {
        Some(api_key_for_auth())
    } else {
        None
    };
    let cfg = ServerConfig {
        host: "127.0.0.1".into(),
        port,
        api_key,
        model_path: None,
        engine,
        allow_model_writes,
        models_dir,
        hf_endpoint: None,
    };
    let rt = tokio::runtime::Runtime::new().context("tokio runtime")?;
    // Printed after bind: the requested port may be taken (Ollama on 11434) and walked past.
    rt.block_on(bfi_server::serve_with_ready(cfg, |addr, d| {
        eprintln!("{}", serve_banner(addr, d))
    }))?;
    Ok(())
}

/// `bfi serve`'s engine options. Its `--adapter` would be for the served default model
/// only (the one adapter rule, `bfi_runtime::options_with_adapter`), and `bfi serve` has
/// none — every request names its model — so the flag is refused, never silently dropped
/// or merged into whatever model a request names.
pub(crate) fn serve_options(flags: &EngineFlags) -> Result<EngineOptions> {
    if let Some(dir) = &flags.adapter {
        bail!(
            "bfi serve --adapter {}: serve has no default model to apply it to; serve a tenant lora-adapter model (tenant/<artifactId>) or use bfi run --adapter",
            dir.display()
        );
    }
    Ok(engine_options(flags))
}

/// The `bfi serve` start line: the bound host and the port written to `bfi.json`.
pub(crate) fn serve_banner(addr: std::net::SocketAddr, d: &bfi_server::Discovery) -> String {
    // SocketAddr's Display brackets an IPv6 host ([::1]:11435).
    format!(
        "bfi serve on {} (written to {})",
        std::net::SocketAddr::new(addr.ip(), d.port),
        bfi_server::discovery_path().display()
    )
}

fn api_key_for_auth() -> String {
    if let Ok(k) = std::env::var("BFI_API_KEY") {
        if !k.is_empty() {
            return k;
        }
    }
    use sha2::{Digest, Sha256};
    let raw = format!(
        "bfi-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let mut h = Sha256::new();
    h.update(raw.as_bytes());
    let k = hex::encode(&h.finalize()[..16]);
    eprintln!("bfi: --auth enabled, API key: {k} (set BFI_API_KEY to pin it)");
    k
}

fn cmd_fit(model: &str, ctx: usize, json: bool, draft: Option<&str>) -> Result<()> {
    let header = fit::resolve_header(model)?;
    let draft = draft.map(fit::resolve_header).transpose()?;
    let estimate = |budget: u64| match &draft {
        Some(draft) => fit::fit_with_draft(&header, draft, ctx, budget, ESTIMATE_DEVICE),
        None => fit::fit_from_header(&header, ctx, budget, ESTIMATE_DEVICE),
    };
    fit::print_fit(&fit::fit_or_page(&header, cpu_budget_bytes(), estimate)?, json)
}

fn cmd_ls() -> Result<()> {
    let scan = scan_store(&models_dir())?;
    for line in ls_lines(&scan) {
        println!("{line}");
    }
    // A directory the store cannot serve is named with the reason, never silently skipped.
    for r in &scan.refused {
        eprintln!("{}", ls_refusal_line(r));
    }
    Ok(())
}

fn cmd_rm(name: &str) -> Result<()> {
    let path = remove_from_store(&models_dir(), name)?;
    println!("removed {}", path.display());
    Ok(())
}

fn cmd_import_ollama(ollama_dir: Option<PathBuf>) -> Result<()> {
    let src = ollama_dir.unwrap_or_else(ollama_models_dir);
    let imported = ollama::import_ollama(&src, &models_dir())?;
    println!("{}", imported.summary(&src));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_serve_banner_prints_the_discovery_port_not_the_requested_one() {
        // Asked for 11434 (taken), bound and wrote 11435: the line must say 11435.
        let addr: std::net::SocketAddr = "127.0.0.1:11435".parse().unwrap();
        let d = bfi_server::Discovery {
            port: 11435,
            pid: 1,
            version: "x".into(),
            token: String::new(),
        };
        let line = serve_banner(addr, &d);
        assert!(line.starts_with("bfi serve on 127.0.0.1:11435 "), "{line}");
        assert!(!line.contains("11434"), "{line}");
    }

    #[test]
    fn regression_a_pull_of_a_name_no_model_could_have_asks_for_nothing() {
        for name in ["tenant/foo", "tenant/foo:Q4"] {
            let refused = cmd_pull(name).unwrap_err().to_string();
            assert_eq!(refused, "pull expects a Hugging Face repo[:quant] (org/name) or alias, got tenant/foo");
        }
    }

    #[test]
    fn regression_a_load_time_adapter_refusal_leads_with_adapter_refused_as_serve_does() {
        let refusal = LoraError::ArchitectureMismatch { adapter: "qwen35".into(), base: "qwen3".into() };
        let e = anyhow::Error::from(refusal.clone()).context("merge adapter");
        let cli = load_error(Path::new("base.gguf"), e).to_string();
        assert_eq!(cli, refusal.refused_message(), "the message bfi serve answers");
        assert!(cli.starts_with("adapter_refused: adapter_architecture_mismatch: "), "{cli}");
        // Any other failure keeps its cause under `load <path>`.
        let other = load_error(Path::new("x.gguf"), anyhow!("no such file"));
        assert_eq!(format!("{other:#}"), "load x.gguf: no such file");
    }

    #[test]
    fn reprobe_reaches_the_engine_and_is_refused_where_nothing_is_measured() {
        let flags = EngineFlags { reprobe: true, ..EngineFlags::default() };
        check_reprobe(&flags, true).unwrap();
        assert!(serve_options(&flags).unwrap().reprobe);
        let refused = check_reprobe(&flags, false).unwrap_err().to_string();
        assert!(refused.contains("--reprobe") && refused.contains("BFI_BACKEND=fastest"), "{refused}");
        check_reprobe(&EngineFlags::default(), false).unwrap();
        assert!(!engine_options(&EngineFlags::default()).reprobe);
    }

    #[test]
    fn regression_serve_refuses_an_adapter_it_has_no_model_for() {
        let flags = EngineFlags { adapter: Some(PathBuf::from("my-lora")), ..EngineFlags::default() };
        let err = serve_options(&flags).unwrap_err().to_string();
        assert!(err.contains("--adapter"), "{err}");
        assert_eq!(serve_options(&EngineFlags::default()).unwrap(), engine_options(&EngineFlags::default()));
    }
}
