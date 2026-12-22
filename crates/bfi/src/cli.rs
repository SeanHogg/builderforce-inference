//! clap subcommands for `bfi`. Every command has `--help`.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

/// Builderforce native inference CLI.
#[derive(Parser, Debug)]
#[command(name = "bfi", version, about = "Builderforce native inference CLI")]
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
    /// Tokens drafted per verify pass with `--spec-lookup`.
    #[arg(long, default_value_t = 4)]
    pub draft_len: usize,
    /// Prefix-cache budget in MiB (cached K/V of earlier prompts). Default 1024.
    #[arg(long)]
    pub prefix_cache_mb: Option<usize>,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Resumable ranged download from Hugging Face with sha256 verification.
    Pull {
        /// `repo[:quant]` or a store alias (see aliases.toml).
        spec: String,
    },
    /// Interactive chat in the terminal. One-shot when `[prompt]` is given.
    Run {
        /// Installed model name, path, or alias.
        model: String,
        /// Optional one-shot prompt (omit for a REPL).
        prompt: Option<String>,
        #[command(flatten)]
        engine: EngineFlags,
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
        #[command(flatten)]
        engine: EngineFlags,
    },
    /// Loaded models, device, VRAM/RAM, tok/s of the last request.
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
    },
    /// Remove a model from `~/.builderforce/models/`.
    Rm {
        /// Model name, file stem, or path under the store.
        model: String,
    },
    /// List models in the store.
    Ls,
    /// llama-bench metric names (`pp512`, `tg128`). With `--spec-lookup`, also times
    /// generation with and without prompt-lookup speculative decoding on a prompt that
    /// rewards copying, and reports both tok/s and the draft acceptance rate.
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
        match parse(&["bfi", "serve", "--port", "9", "--auth", "--models-dir", "/tmp/m"]).cmd {
            Commands::Serve {
                port,
                auth,
                models_dir,
                engine,
            } => {
                assert_eq!(port, 9);
                assert!(auth);
                assert_eq!(models_dir.unwrap(), PathBuf::from("/tmp/m"));
                assert!(!engine.spec_lookup, "speculative decoding is opt-in");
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
            "bench-kernel",
            "import-ollama",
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
