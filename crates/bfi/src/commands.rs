//! Command implementations dispatched from clap.

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use bfi_runtime::serve_metrics::{timed_generate, timed_load, ServeMetrics};
use bfi_runtime::{
    aliases, models_dir, scan_store, Engine, EngineOptions, LoraDir, LoraError, SampleParams, SpecDraft, SpecLookup,
};
use bfi_server::ServerConfig;

use crate::cli::{Commands, EngineFlags};
use crate::fit::{self, cpu_budget_bytes, device_label};
use crate::hf::{self, dest_path, download_resumable, parse_spec};
use crate::ollama::{self, ollama_models_dir};
use crate::store::{format_bytes, ls_line, remove_from_store, resolve_local_model};

pub fn dispatch(cmd: Commands) -> Result<()> {
    match cmd {
        Commands::Pull { spec } => cmd_pull(&spec),
        Commands::Run { model, prompt, engine, metrics_json } => cmd_run(&model, prompt.as_deref(), &engine, metrics_json),
        Commands::Serve {
            port,
            auth,
            models_dir,
            engine,
        } => cmd_serve(port, auth, models_dir, &engine),
        Commands::Ps { port } => cmd_ps(port),
        Commands::Fit { model, ctx, json, draft_model } => cmd_fit(&model, ctx, json, draft_model.as_deref()),
        Commands::Rm { model } => cmd_rm(&model),
        Commands::Ls => cmd_ls(),
        Commands::Verify { model } => crate::verify::run(&model),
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
    let aliases = aliases().unwrap_or_default();
    let spec = parse_spec(spec_raw, &aliases);
    if hf::looks_like_path(&spec.repo) {
        bail!("pull expects a Hugging Face repo[:quant] or alias, got {}", spec.repo);
    }
    let remote = hf::resolve_remote(&spec)?;
    let filename = Path::new(&remote.path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf");
    let dest = dest_path(&models_dir(), &spec, filename);
    let path = download_resumable(&remote, &dest)?;
    println!("pulled {}", path.display());
    Ok(())
}

/// Clap flags → engine options (unset flags keep the engine defaults).
pub(crate) fn engine_options(flags: &EngineFlags) -> EngineOptions {
    let mut opts = EngineOptions::default();
    opts.lora_adapter = flags.adapter.as_ref().map(LoraDir::new);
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

fn cmd_run(model: &str, prompt: Option<&str>, flags: &EngineFlags, metrics_json: bool) -> Result<()> {
    let local = resolve_local_model(model)?;
    let path = &local.path;
    let opts = local.options(flags);
    match &opts.lora_adapter {
        Some(a) => eprintln!("loading {} with adapter {}", path.display(), a.dir.display()),
        None => eprintln!("loading {}", path.display()),
    }
    if metrics_json {
        let prompt = prompt.ok_or_else(|| anyhow!("--metrics-json times a one-shot run: give a prompt"))?;
        let (mut engine, load_ms) = timed_load(path, opts).map_err(|e| load_error(path, e))?;
        let run = timed_generate(&mut engine, prompt, SampleParams::default())?;
        // The completion goes to stderr so stdout is the one JSON object.
        eprintln!("{}", run.text);
        println!("{}", ServeMetrics::of(load_ms, &engine, &run).to_json(&local.span_extra(model)));
        return Ok(());
    }
    let mut engine = Engine::load_with(path, opts).map_err(|e| load_error(path, e))?;
    match prompt {
        Some(p) => {
            let out = engine.generate(p, SampleParams::default())?;
            println!("{out}");
        }
        None => interactive(&mut engine)?,
    }
    Ok(())
}

fn interactive(engine: &mut Engine) -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut lines = stdin.lock().lines();
    eprintln!("bfi chat — empty line or /bye to quit");
    loop {
        write!(stdout, "> ")?;
        stdout.flush()?;
        let Some(line) = lines.next() else {
            break;
        };
        let line = line?;
        let t = line.trim();
        if t.is_empty() || t == "/bye" || t == "/exit" {
            break;
        }
        let out = engine.generate(t, SampleParams::default())?;
        println!("{out}");
    }
    Ok(())
}

fn cmd_serve(port: u16, auth: bool, models_dir: Option<PathBuf>, flags: &EngineFlags) -> Result<()> {
    let engine = serve_options(flags)?;
    if let Some(dir) = models_dir {
        std::env::set_var("BFI_MODELS_DIR", &dir);
    }
    let api_key = if auth {
        Some(api_key_for_auth())
    } else {
        None
    };
    let cfg = ServerConfig { host: "127.0.0.1".into(), port, api_key, model_path: None, engine };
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

fn cmd_ps(port: u16) -> Result<()> {
    let url = format!("http://127.0.0.1:{port}/api/ps");
    let body: serde_json::Value = match ureq::get(&url).call() {
        Ok(resp) => resp.into_json().context("/api/ps JSON")?,
        Err(ureq::Error::Status(status, resp)) => {
            bail!("server HTTP {status}: {}", resp.into_string().unwrap_or_default());
        }
        Err(e) => {
            eprintln!("bfi ps: server not running at {url} ({e})");
            print_ps_table(&[]);
            return Ok(());
        }
    };
    let models = body
        .get("models")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let ram = sys.used_memory();
    let device = device_label();

    println!(
        "{:<24} {:<8} {:>10} {:>10} {:>8}",
        "NAME", "DEVICE", "RAM", "VRAM", "TOK/S"
    );
    if models.is_empty() {
        println!("(no models loaded)");
        return Ok(());
    }
    for m in models {
        let name = m
            .get("name")
            .or_else(|| m.get("model"))
            .and_then(|v| v.as_str())
            .unwrap_or("?");
        let tok = m
            .get("tokPerSec")
            .or_else(|| m.get("tok_s"))
            .and_then(|v| v.as_f64())
            .map(|t| format!("{t:.1}"))
            .unwrap_or_else(|| "-".into());
        let vram = m
            .get("vramBytes")
            .and_then(|v| v.as_u64())
            .map(format_bytes)
            .unwrap_or_else(|| "-".into());
        println!(
            "{:<24} {:<8} {:>10} {:>10} {:>8}",
            name,
            m.get("device")
                .and_then(|v| v.as_str())
                .unwrap_or(&device),
            format_bytes(ram),
            vram,
            tok
        );
    }
    Ok(())
}

fn print_ps_table(rows: &[String]) {
    println!(
        "{:<24} {:<8} {:>10} {:>10} {:>8}",
        "NAME", "DEVICE", "RAM", "VRAM", "TOK/S"
    );
    if rows.is_empty() {
        println!("(no models loaded)");
    }
}

fn cmd_fit(model: &str, ctx: usize, json: bool, draft: Option<&str>) -> Result<()> {
    let header = fit::resolve_header(model)?;
    let report = match draft {
        Some(d) => fit::fit_with_draft(&header, &fit::resolve_header(d)?, ctx, cpu_budget_bytes(), &device_label())?,
        None => fit::fit_from_header(&header, ctx, cpu_budget_bytes(), &device_label())?,
    };
    fit::print_fit(&report, json)
}

fn cmd_ls() -> Result<()> {
    let scan = scan_store(&models_dir())?;
    for m in &scan.models {
        println!("{}", ls_line(m));
    }
    // A directory the store cannot serve is named with the reason, never silently skipped.
    for r in &scan.refused {
        // The coded reason is exactly `adapter_base_missing: <base ref>`; the hint is here.
        let hint = if r.adapter_refusal().is_some() { "; install the base artifact, or bfi pull a GGUF of it" } else { "" };
        eprintln!("bfi ls: not served: {} ({}{hint})", r.path.display(), r.reason);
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
    let n = ollama::import_ollama(&src, &models_dir())?;
    println!("imported {n} model(s) from {}", src.display());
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
    fn regression_serve_refuses_an_adapter_it_has_no_model_for() {
        let flags = EngineFlags { adapter: Some(PathBuf::from("my-lora")), ..EngineFlags::default() };
        let err = serve_options(&flags).unwrap_err().to_string();
        assert!(err.contains("--adapter"), "{err}");
        assert_eq!(serve_options(&EngineFlags::default()).unwrap(), engine_options(&EngineFlags::default()));
    }
}
