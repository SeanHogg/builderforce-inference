//! Builderforce native inference CLI (`bfi`).
//!
//! Subcommands: `pull`, `run`, `serve`, `ps`, `fit`, `rm`, `ls`, `tune`, `bench`, `bench-agent`,
//! `bench-kernel`, `import-ollama`, `verify`. See PRD §5.6–5.7.

pub mod bench;
pub mod bench_agent;
pub mod bench_kernel;
pub mod cli;
pub mod commands;
pub mod fit;
pub mod licenses;
pub mod ollama;
pub mod ps;
mod run;
pub mod store;
mod tune;
pub mod verify;

/// Hugging Face resolve and download: [`bfi_store`]'s, re-exported.
pub use bfi_store::hf;
pub use cli::{Cli, Commands};

use anyhow::Result;
use clap::Parser;

/// Parse argv and run the selected subcommand. `--licenses` runs none, so clap, which
/// requires one, never sees it ([`Cli`]'s help names it).
pub fn run() -> Result<()> {
    if std::env::args_os().nth(1).is_some_and(|arg| arg == "--licenses") {
        return licenses::print_licenses(&mut std::io::stdout().lock());
    }
    let cli = Cli::parse();
    // Run waits for model resolution. Tune benchmarks in separate processes.
    if !matches!(cli.cmd, Commands::Run { .. } | Commands::Tune { .. }) {
        bfi_core::init_global_pool();
    }
    commands::dispatch(cli.cmd)
}
