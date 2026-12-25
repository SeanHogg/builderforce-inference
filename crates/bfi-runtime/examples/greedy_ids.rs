//! Greedy token ids from bfi, for the llama.cpp equivalence check (`.github/workflows/arch-parity.yml`):
//!
//! `cargo run --release -p bfi-runtime --example greedy_ids -- <gguf> --prompt <text> [--ids 1,2,3] [-n 32]`
//!
//! Prints one JSON object: `tokenized`, bfi's ids for `--prompt` (BOS per the GGUF), and
//! `generated`, `-n` greedy (argmax, lowest id on a tie) ids continuing `--ids` when given
//! (llama.cpp's tokenization, so the model is compared on the same input), else
//! `tokenized`. No sampler, no chat template, no stop token: exactly `n` forwards.

use std::sync::Arc;

use anyhow::{anyhow, bail, Context};
use bfi_core::CpuBackend;
use bfi_gguf::GgufFile;
use bfi_models::{load_model, SeqState};
use bfi_runtime::Tokenizer;

struct Args {
    gguf: String,
    prompt: String,
    ids: Option<Vec<u32>>,
    n: usize,
}

fn parse_args() -> anyhow::Result<Args> {
    let mut it = std::env::args().skip(1);
    let gguf = it.next().ok_or_else(|| anyhow!("usage: greedy_ids <gguf> --prompt <text> [--ids 1,2] [-n 32]"))?;
    let (mut prompt, mut ids, mut n) = (None, None, 32);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| anyhow!("{flag} needs a value"));
        match flag.as_str() {
            "--prompt" => prompt = Some(value()?),
            "--ids" => {
                let list = value()?;
                let parsed: Result<Vec<u32>, _> = list.split(',').map(|s| s.trim().parse::<u32>()).collect();
                ids = Some(parsed.with_context(|| format!("--ids {list:?}"))?);
            }
            "-n" => n = value()?.parse().context("-n")?,
            other => bail!("unknown flag {other}"),
        }
    }
    let prompt = prompt.ok_or_else(|| anyhow!("--prompt is required"))?;
    Ok(Args { gguf, prompt, ids, n })
}

/// The index of the largest logit, the lowest index on a tie.
fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn main() -> anyhow::Result<()> {
    let args = parse_args()?;
    let file = GgufFile::open(std::path::Path::new(&args.gguf)).with_context(|| format!("open {}", args.gguf))?;
    let tokenizer = Tokenizer::from_header(file.header())?;
    let tokenized = tokenizer.encode(&args.prompt, true)?;
    let input = args.ids.clone().unwrap_or_else(|| tokenized.clone());
    anyhow::ensure!(!input.is_empty(), "empty prompt");

    let model = load_model(&file, Arc::new(CpuBackend))?;
    // The cache holds this run only, not the trained context (Phi-3's would be 3 GiB).
    let mut layout = model.state_layout();
    layout.n_ctx = layout.n_ctx.min(input.len() + args.n);
    let mut state = SeqState::allocate(&layout);
    let pos: Vec<i32> = (0..input.len() as i32).collect();
    let mut logits = model.forward(&input, &pos, &mut state)?;
    let mut generated = Vec::with_capacity(args.n);
    for step in 0..args.n {
        let id = argmax(logits.as_slice());
        generated.push(id);
        if step + 1 < args.n {
            let p = (input.len() + step) as i32;
            logits = model.forward(&[id], &[p], &mut state)?;
        }
    }
    let out = serde_json::json!({
        "architecture": model.architecture(),
        "tokenized": tokenized,
        "input": input,
        "generated": generated,
        "text": tokenizer.decode(&generated)?,
    });
    println!("{out}");
    Ok(())
}
