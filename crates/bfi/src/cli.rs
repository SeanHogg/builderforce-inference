//! clap subcommands for `bfi`. Every command has `--help`.

use std::path::PathBuf;

use bfi_runtime::LORA_ARCHITECTURES;
use clap::{Args, Parser, Subcommand};

/// Builderforce native inference CLI.
#[derive(Parser, Debug)]
#[command(name = "bfi", version, about = "Builderforce native inference CLI")]
#[command(after_help = "bfi --licenses prints bfi's licence and the notices of the projects and crates in it.")]
pub struct Cli {
    #[command(subcommand)]
    pub cmd: Commands,
}

/// Engine options shared by every command that loads a model.
#[derive(Args, Debug, Clone, Default)]
pub struct EngineFlags {
    /// Prompt-lookup speculative decoding: draft tokens from n-gram matches in the
    /// context and verify them in one forward pass. Off by default.
    #[arg(long)]
    pub spec_lookup: bool,
    /// Draft-model speculative decoding: a smaller GGUF with the target's vocabulary
    /// proposes `--draft-len` tokens, the target verifies them in one batched pass. Off by
    /// default; exclusive with `--spec-lookup`.
    #[arg(long)]
    pub draft_model: Option<PathBuf>,
    /// Tokens drafted per verify pass with `--spec-lookup` or `--draft-model`.
    #[arg(long, default_value_t = 4)]
    pub draft_len: usize,
    /// Prefix-cache budget in MiB (cached K/V of earlier prompts). Default 1024.
    #[arg(long)]
    pub prefix_cache_mb: Option<usize>,
    #[arg(long, help = adapter_help())]
    pub adapter: Option<PathBuf>,
    /// With `BFI_BACKEND=fastest`: measure the CPU and the GPU for the model again, also
    /// when its GPU failed before. `bfi serve` does so once per model. For one start: in a
    /// service's command it forgets at every restart that the GPU ended bfi, so a driver
    /// that crashes does so again and again.
    #[arg(long)]
    pub reprobe: bool,
}

fn adapter_help() -> String {
    format!(
        "A PEFT LoRA adapter directory (`adapter_config.json` + `adapter_model.safetensors`) merged into \
         the model at load ({}). Merged tensors are held as f32",
        LORA_ARCHITECTURES.join(", ")
    )
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Resumable ranged download from Hugging Face with sha256 verification.
    Pull {
        /// `repo[:quant]` or a store alias (see aliases.toml).
        spec: String,
    },
    /// Interactive chat in the terminal. One-shot when `[prompt]` is given.
    ///
    /// What is said goes through the model's chat template, as `bfi serve` renders it.
    Run {
        /// Installed model name, path, or alias.
        model: String,
        /// Optional one-shot prompt (omit for a REPL).
        prompt: Option<String>,
        #[command(flatten)]
        engine: EngineFlags,
        /// Time the one-shot run and print one JSON object of `own_model.serve` metrics
        /// (engine, host, loadMs, firstTokenMs, decodeTokensPerSec, residentBytes,
        /// cacheHit, device, gpuBusyMs, gpuPeakBytes) on stdout; the completion goes to stderr.
        #[arg(long)]
        metrics_json: bool,
        /// Give the model the text as it is, without its chat template or earlier turns, and
        /// decode greedily: for a base model, or a benchmark that needs an exact prompt.
        #[arg(long)]
        raw: bool,
    },
    /// Start the HTTP server (OpenAI / Anthropic / Ollama dialects).
    Serve {
        /// Bind port. Default 11434 (Ollama-compatible).
        #[arg(long, default_value_t = 11434)]
        port: u16,
        /// Require a bearer key on `/v1/*`. Uses `BFI_API_KEY`, or generates one.
        #[arg(long)]
        auth: bool,
        /// Model store directory (also set as `BFI_MODELS_DIR`).
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Let `/api/pull` and `/api/delete` change the store (also `BFI_ALLOW_MODEL_WRITES`).
        /// Requires `--auth`, and binds loopback only: without it the routes answer 403.
        #[arg(long)]
        allow_model_writes: bool,
        #[command(flatten)]
        engine: EngineFlags,
    },
    /// Loaded models, device, VRAM/RAM, tok/s of the last request, why that device.
    Ps {
        /// Server port to query. Default 11434.
        #[arg(long, default_value_t = 11434)]
        port: u16,
    },
    /// Memory need vs this machine. Header-only HTTP range before download.
    ///
    /// PRD §5.7: weights + KV(ctx) + recurrent state + activations + overhead.
    Fit {
        /// Local path, `repo[:quant]`, or alias.
        model: String,
        /// Context length used for the report.
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// Print the PRD JSON object instead of a table.
        #[arg(long)]
        json: bool,
        /// A speculative draft model loaded beside it (path, `repo[:quant]`, or alias):
        /// its weights and KV are counted too.
        #[arg(long)]
        draft_model: Option<String>,
    },
    /// Remove a model from `~/.builderforce/models/`.
    Rm {
        /// Model name, file stem, or path under the store.
        model: String,
    },
    /// List models in the store.
    Ls,
    /// Verify a stored tenant artifact against its manifest: every file's size and digest
    /// (`sha256` or `sha256-parts-32MiB`, streamed). `ls`, `run` and `serve` never hash.
    Verify {
        /// Tenant model name (`tenant/<artifactId>`) or artifact id.
        model: String,
    },
    /// Compare CPU thread counts for a local GGUF. Save a verified gain for plain `bfi run`.
    Tune {
        /// Installed model name, path, or alias.
        model: String,
    },
    /// llama-bench metric names (`pp512`, `tg128`). With `--spec-lookup` (on a prompt that
    /// rewards copying) or `--draft-model` (on ordinary prompts), also times generation
    /// with and without speculative decoding and reports tok/s and the acceptance rate.
    Bench {
        /// Installed model name, path, or alias.
        model: String,
        /// Prompt-processing token count (metric `pp{N}`).
        #[arg(long, default_value_t = 512)]
        pp: usize,
        /// Token-generation count (metric `tg{N}`).
        #[arg(long, default_value_t = 128)]
        tg: usize,
        #[command(flatten)]
        engine: EngineFlags,
        /// Print one JSON object of `own_model.serve` metrics (from the `tg` run) plus
        /// `ppTokensPerSec` / `tgTokensPerSec`, instead of the table.
        #[arg(long)]
        metrics_json: bool,
    },
    /// Agent-loop workload: every turn resends one long shared prefix (system prompt,
    /// tools, repo context) plus a new short suffix. Reports time-to-first-token per turn
    /// with prefix reuse and with the prefix cache cleared before every turn.
    BenchAgent {
        /// Installed model name, path, or alias.
        model: String,
        /// Tokens of the shared prefix (rounded up to whole lines of context).
        #[arg(long, default_value_t = 2048)]
        prefix_tokens: usize,
        /// Turns per mode.
        #[arg(long, default_value_t = 6)]
        turns: usize,
        /// Tokens generated per turn (greedy).
        #[arg(long, default_value_t = 16)]
        gen: usize,
        /// Measure only `reuse` or only `cold` (default: both, interleaved per turn).
        #[arg(long, value_enum)]
        only: Option<crate::bench_agent::Mode>,
        /// Write the exact prompts as JSON (to replay them against another server).
        #[arg(long)]
        dump_prompts: Option<PathBuf>,
        #[command(flatten)]
        engine: EngineFlags,
    },
    /// Time GEMV (decode) and small GEMM (prefill) through the backend for every
    /// supported weight type, plus the fused PQ2_0 / PTQ1_0 GEMV; project tok/s (PRD M1).
    BenchKernel {
        /// Optional GGUF: times every supported 2-D tensor. When omitted, a synthetic
        /// `--n-out` x `--n-in` matrix of `--dtype` (default Bonsai-27B hidden=5120).
        #[arg(long)]
        gguf: Option<PathBuf>,
        /// Rows of the synthetic matrix (ignored when `--gguf` is set).
        #[arg(long, default_value_t = 5120)]
        n_out: usize,
        /// Columns / hidden size of the synthetic matrix.
        #[arg(long, default_value_t = 5120)]
        n_in: usize,
        /// Timed iterations after one warmup.
        #[arg(long, default_value_t = 10)]
        iters: usize,
        /// Synthetic dtype: `pq2`, `ptq1`, `q1_0`, `q8_0`, `q4_k`, `q5_k` or `q6_k`.
        #[arg(long, default_value = "pq2")]
        dtype: String,
        /// Activation rows per timed matmul (1 = decode GEMV).
        #[arg(long, default_value_t = 1)]
        tokens: usize,
        /// Also time a prefill-shaped matmul with this many activation rows (e.g. 64).
        #[arg(long)]
        prefill: Option<usize>,
    },
    /// Link Ollama blob-store GGUFs into our store (no re-download).
    ImportOllama {
        /// Ollama models dir. Default `$OLLAMA_MODELS` or `~/.ollama/models`.
        #[arg(long)]
        ollama_dir: Option<PathBuf>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn parse(args: &[&str]) -> Cli {
        Cli::try_parse_from(args).unwrap_or_else(|e| panic!("{e}"))
    }

    fn help_text(args: &[&str]) -> String {
        let err = Cli::try_parse_from(args).expect_err("help should not parse as Ok");
        err.to_string()
    }

    #[test]
    fn parses_every_subcommand() {
        assert!(matches!(parse(&["bfi", "ls"]).cmd, Commands::Ls));
        assert!(matches!(
            parse(&["bfi", "pull", "Qwen/Qwen3-0.6B-GGUF:Q4_K_M"]).cmd,
            Commands::Pull { .. }
        ));
        assert!(matches!(
            parse(&["bfi", "run", "qwen3", "hello"]).cmd,
            Commands::Run { .. }
        ));
        assert!(matches!(parse(&["bfi", "ps"]).cmd, Commands::Ps { .. }));
        assert!(matches!(
            parse(&["bfi", "fit", "m", "--ctx", "2048", "--json"]).cmd,
            Commands::Fit { json: true, ctx: 2048, .. }
        ));
        assert!(matches!(parse(&["bfi", "rm", "m"]).cmd, Commands::Rm { .. }));
        match parse(&["bfi", "verify", "tenant/a1"]).cmd {
            Commands::Verify { model } => assert_eq!(model, "tenant/a1"),
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            parse(&["bfi", "bench", "m", "--pp", "256", "--tg", "64"]).cmd,
            Commands::Bench { pp: 256, tg: 64, .. }
        ));
        match parse(&[
            "bfi",
            "bench-kernel",
            "--n-out",
            "4",
            "--n-in",
            "128",
            "--iters",
            "2",
            "--dtype",
            "ptq1",
        ])
        .cmd
        {
            Commands::BenchKernel {
                n_out,
                n_in,
                iters,
                dtype,
                gguf,
                tokens,
                prefill,
            } => {
                assert_eq!(n_out, 4);
                assert_eq!(n_in, 128);
                assert_eq!(iters, 2);
                assert_eq!(dtype, "ptq1");
                assert!(gguf.is_none());
                assert_eq!(tokens, 1, "decode GEMV by default");
                assert_eq!(prefill, None, "prefill timing is opt-in");
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            parse(&["bfi", "import-ollama"]).cmd,
            Commands::ImportOllama { .. }
        ));
        match parse(&["bfi", "serve", "--port", "9", "--auth", "--models-dir", "/tmp/m", "--allow-model-writes"]).cmd {
            Commands::Serve {
                port,
                auth,
                models_dir,
                allow_model_writes,
                engine,
            } => {
                assert_eq!(port, 9);
                assert!(auth);
                assert_eq!(models_dir.unwrap(), PathBuf::from("/tmp/m"));
                assert!(allow_model_writes);
                assert!(!engine.spec_lookup, "speculative decoding is opt-in");
            }
            other => panic!("{other:?}"),
        }
        match parse(&["bfi", "serve"]).cmd {
            Commands::Serve { allow_model_writes, auth, .. } => {
                assert!(!allow_model_writes, "writes are opt-in");
                assert!(!auth);
            }
            other => panic!("{other:?}"),
        }
        match parse(&["bfi", "bench", "m", "--spec-lookup", "--draft-len", "6", "--prefix-cache-mb", "64"]).cmd {
            Commands::Bench { engine, .. } => {
                assert!(engine.spec_lookup);
                assert_eq!(engine.draft_len, 6);
                assert_eq!(engine.prefix_cache_mb, Some(64));
            }
            other => panic!("{other:?}"),
        }
        match parse(&["bfi", "bench", "m", "--draft-model", "d.gguf", "--draft-len", "5"]).cmd {
            Commands::Bench { engine, .. } => {
                assert_eq!(engine.draft_model, Some(PathBuf::from("d.gguf")));
                assert_eq!(engine.draft_len, 5);
                assert!(!engine.spec_lookup);
            }
            other => panic!("{other:?}"),
        }
        match parse(&["bfi", "bench-agent", "m", "--prefix-tokens", "3000", "--turns", "4", "--only", "reuse"]).cmd {
            Commands::BenchAgent { prefix_tokens, turns, gen, only, dump_prompts, engine, .. } => {
                assert_eq!((prefix_tokens, turns, gen), (3000, 4, 16));
                assert_eq!(only, Some(crate::bench_agent::Mode::Reuse));
                assert!(dump_prompts.is_none());
                assert!(engine.draft_model.is_none(), "no draft model unless asked");
            }
            other => panic!("{other:?}"),
        }
        match parse(&["bfi", "run", "m", "hi", "--spec-lookup"]).cmd {
            Commands::Run { engine, prompt, .. } => {
                assert!(engine.spec_lookup);
                assert_eq!(engine.draft_len, 4);
                assert_eq!(prompt.as_deref(), Some("hi"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn regression_the_adapter_flags_help_names_every_family_that_takes_one() {
        // regression: it went on naming qwen3 and qwen35 alone.
        let help = Cli::try_parse_from(["bfi", "run", "--help"]).unwrap_err().to_string();
        let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(help.contains(&format!("at load ({})", LORA_ARCHITECTURES.join(", "))), "{help}");
    }

    #[test]
    fn adapter_and_metrics_json_flags_parse() {
        match parse(&["bfi", "run", "m", "hi", "--adapter", "lora", "--metrics-json"]).cmd {
            Commands::Run { engine, metrics_json, .. } => {
                assert_eq!(engine.adapter, Some(PathBuf::from("lora")));
                assert!(metrics_json);
            }
            other => panic!("{other:?}"),
        }
        match parse(&["bfi", "serve", "--adapter", "lora"]).cmd {
            Commands::Serve { engine, .. } => assert_eq!(engine.adapter, Some(PathBuf::from("lora"))),
            other => panic!("{other:?}"),
        }
        match parse(&["bfi", "bench", "m", "--metrics-json"]).cmd {
            Commands::Bench { metrics_json, engine, .. } => {
                assert!(metrics_json);
                assert!(engine.adapter.is_none(), "no adapter unless asked");
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(parse(&["bfi", "run", "m"]).cmd, Commands::Run { metrics_json: false, .. }));
    }

    #[test]
    fn raw_is_opt_in_on_run() {
        assert!(matches!(parse(&["bfi", "run", "m", "hi", "--raw"]).cmd, Commands::Run { raw: true, .. }));
        assert!(matches!(parse(&["bfi", "run", "m", "hi"]).cmd, Commands::Run { raw: false, .. }));
    }

    #[test]
    fn reprobe_is_opt_in_on_run_and_serve() {
        for (args, wanted) in [
            (&["bfi", "run", "m", "--reprobe"][..], true),
            (&["bfi", "serve", "--reprobe"][..], true),
            (&["bfi", "run", "m"][..], false),
            (&["bfi", "serve"][..], false),
        ] {
            let (Commands::Run { engine, .. } | Commands::Serve { engine, .. }) = parse(args).cmd else { panic!("{args:?}") };
            assert_eq!(engine.reprobe, wanted, "{args:?}");
        }
    }

    #[test]
    fn bench_kernel_takes_k_quant_dtypes_tokens_and_prefill() {
        match parse(&[
            "bfi", "bench-kernel", "--dtype", "q4_k", "--tokens", "8", "--prefill", "64", "--gguf", "m.gguf",
        ])
        .cmd
        {
            Commands::BenchKernel { dtype, tokens, prefill, gguf, n_out, n_in, iters } => {
                assert_eq!(dtype, "q4_k");
                assert_eq!(tokens, 8);
                assert_eq!(prefill, Some(64));
                assert_eq!(gguf, Some(PathBuf::from("m.gguf")));
                assert_eq!((n_out, n_in, iters), (5120, 5120, 10));
            }
            other => panic!("{other:?}"),
        }
        let help = help_text(&["bfi", "bench-kernel", "--help"]);
        assert!(help.contains("--prefill") && help.contains("--tokens") && help.contains("q4_k"), "{help}");
    }

    #[test]
    fn help_for_each_command() {
        for cmd in [
            "pull",
            "run",
            "serve",
            "ps",
            "fit",
            "rm",
            "ls",
            "bench",
            "bench-agent",
            "bench-kernel",
            "import-ollama",
            "verify",
        ] {
            let text = help_text(&["bfi", cmd, "--help"]);
            assert!(
                text.contains("Usage") || text.contains("Usage:"),
                "{cmd} help:\n{text}"
            );
        }
        let root = help_text(&["bfi", "--help"]);
        assert!(root.contains("pull"));
        assert!(root.contains("import-ollama"));
    }
}
