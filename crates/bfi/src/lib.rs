//! Builderforce native inference CLI (`bfi`).
//!
//! Subcommands: `pull`, `run`, `serve`, `ps`, `fit`, `rm`, `ls`, `bench`, `bench-agent`,
//! `bench-kernel`, `import-ollama`, `verify`. See PRD §5.6–5.7.

pub mod bench;
pub mod bench_agent;
pub mod bench_kernel;
pub mod cli;
pub mod commands;
pub mod fit;
pub mod hf;
pub mod ollama;
pub mod ps;
pub mod store;
pub mod verify;

pub use cli::{Cli, Commands};

use anyhow::Result;
use clap::Parser;

/// Parse argv and run the selected subcommand.
pub fn run() -> Result<()> {
    let cli = Cli::parse();
    bfi_core::init_global_pool();
    commands::dispatch(cli.cmd)
}
