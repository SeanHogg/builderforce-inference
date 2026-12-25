//! Greedy token ids from bfi, for the llama.cpp equivalence check (`.github/workflows/arch-parity.yml`):
//!
//! `cargo run --release -p bfi-runtime --example greedy_ids -- <gguf> --prompt <text> [--ids 1,2,3] [-n 32]
//!  [--force 7,8 --candidates "7,9;8,2"]`
//!
//! Prints one JSON object: `tokenized`, bfi's ids for `--prompt` (BOS per the GGUF), and
//! `generated`, `-n` greedy (argmax, lowest id on a tie) ids continuing `--ids` when given
//! (llama.cpp's tokenization, so the model is compared on the same input), else
//! `tokenized`. No sampler, no chat template, no stop token: exactly `n` forwards.
//!
//! With `--force` (llama.cpp's generated ids) a second, teacher-forced pass over the same
//! input feeds those ids instead of bfi's own choices, so every step is compared in the
//! same context. `forced` then holds one entry per forced id, all read BEFORE that id is
//! fed: `argmax`, `argmax_logprob`, and `logprobs`, the log-softmax over the whole
//! vocabulary of that step's `--candidates` (steps separated by `;`, ids by `,`).

use std::sync::Arc;

use anyhow::{anyhow, bail, Context};
use bfi_core::CpuBackend;
use bfi_gguf::GgufFile;
use bfi_models::{load_model, Logits, Model, SeqState};
use bfi_runtime::Tokenizer;

struct Args {
    gguf: String,
    prompt: String,
    ids: Option<Vec<u32>>,
    n: usize,
    force: Vec<u32>,
    /// Per forced id, the ids whose log-probabilities to print.
    candidates: Vec<Vec<u32>>,
}

fn parse_ids(list: &str) -> anyhow::Result<Vec<u32>> {
    let ids: Result<Vec<u32>, _> = list.split(',').map(|s| s.trim().parse::<u32>()).collect();
    ids.with_context(|| format!("token ids {list:?}"))
}

fn parse_args() -> anyhow::Result<Args> {
    let mut it = std::env::args().skip(1);
    let gguf = it.next().ok_or_else(|| anyhow!("usage: greedy_ids <gguf> --prompt <text> [--ids 1,2] [-n 32]"))?;
    let (mut prompt, mut ids, mut n) = (None, None, 32);
    let mut force: Vec<u32> = Vec::new();
    let mut candidates: Vec<Vec<u32>> = Vec::new();
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| anyhow!("{flag} needs a value"));
        match flag.as_str() {
            "--prompt" => prompt = Some(value()?),
            "--ids" => ids = Some(parse_ids(&value()?).context("--ids")?),
            "--force" => force = parse_ids(&value()?).context("--force")?,
            "--candidates" => {
                let steps: anyhow::Result<Vec<Vec<u32>>> = value()?.split(';').map(parse_ids).collect();
                candidates = steps.context("--candidates")?;
            }
            "-n" => n = value()?.parse().context("-n")?,
            other => bail!("unknown flag {other}"),
        }
    }
    let prompt = prompt.ok_or_else(|| anyhow!("--prompt is required"))?;
    if force.len() != candidates.len() {
        bail!("--force has {} ids but --candidates has {} steps", force.len(), candidates.len());
    }
    Ok(Args { gguf, prompt, ids, n, force, candidates })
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

/// `v[id] - ln Σ exp(v)` for each of `ids`, over the whole vocabulary (f64, max subtracted).
fn log_probs(v: &[f32], ids: &[u32]) -> anyhow::Result<Vec<f64>> {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let log_sum = v.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
    ids.iter()
        .map(|&id| {
            let x = *v.get(id as usize).ok_or_else(|| anyhow!("token id {id} >= vocabulary {}", v.len()))?;
            Ok(x as f64 - max - log_sum)
        })
        .collect()
}

/// Prefill `input`, then for `n` steps hand the step's logits to `next`, which returns the
/// id to feed (the last step's is not fed).
fn decode(
    model: &dyn Model,
    input: &[u32],
    n: usize,
    mut next: impl FnMut(usize, &Logits) -> anyhow::Result<u32>,
) -> anyhow::Result<()> {
    if n == 0 {
        return Ok(());
    }
    // The cache holds this run only, not the trained context (Phi-3's would be 3 GiB).
    let mut layout = model.state_layout();
    layout.n_ctx = layout.n_ctx.min(input.len() + n);
    let mut state = SeqState::allocate(&layout);
    let pos: Vec<i32> = (0..input.len() as i32).collect();
    let mut logits = model.forward(input, &pos, &mut state)?;
    for step in 0..n {
        let id = next(step, &logits)?;
        if step + 1 < n {
            let p = (input.len() + step) as i32;
            logits = model.forward(&[id], &[p], &mut state)?;
        }
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args = parse_args()?;
    let file = GgufFile::open(std::path::Path::new(&args.gguf)).with_context(|| format!("open {}", args.gguf))?;
    let tokenizer = Tokenizer::from_header(file.header())?;
    let tokenized = tokenizer.encode(&args.prompt, true)?;
    let input = args.ids.clone().unwrap_or_else(|| tokenized.clone());
    anyhow::ensure!(!input.is_empty(), "empty prompt");

    let model = load_model(&file, Arc::new(CpuBackend))?;
    let mut generated = Vec::with_capacity(args.n);
    decode(model.as_ref(), &input, args.n, |_, logits| {
        let id = argmax(logits.as_slice());
        generated.push(id);
        Ok(id)
    })?;
    let mut forced = Vec::with_capacity(args.force.len());
    decode(model.as_ref(), &input, args.force.len(), |step, logits| {
        let v = logits.as_slice();
        let id = argmax(v);
        forced.push(serde_json::json!({
            "argmax": id,
            "argmax_logprob": log_probs(v, &[id])?[0],
            "logprobs": log_probs(v, &args.candidates[step])?,
        }));
        Ok(args.force[step])
    })?;
    let out = serde_json::json!({
        "architecture": model.architecture(),
        "tokenized": tokenized,
        "input": input,
        "generated": generated,
        "forced": forced,
        "text": tokenizer.decode(&generated)?,
    });
    println!("{out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_probs_are_the_log_softmax_over_every_logit() {
        // softmax of ln 1, ln 2, ln 5 = 1/8, 2/8, 5/8; a large offset must not overflow.
        for offset in [0.0f32, 500.0] {
            let v = [1f32.ln() + offset, 2f32.ln() + offset, 5f32.ln() + offset];
            let got = log_probs(&v, &[2, 0]).unwrap();
            assert!((got[0] - (5f64 / 8.0).ln()).abs() < 1e-3, "{got:?}");
            assert!((got[1] - (1f64 / 8.0).ln()).abs() < 1e-3, "{got:?}");
        }
        assert!(log_probs(&[0.0], &[1]).is_err(), "an id outside the vocabulary");
    }

    #[test]
    fn argmax_takes_the_lowest_id_on_a_tie() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0]), 1);
    }

    #[test]
    fn id_lists_parse_or_name_the_bad_one() {
        assert_eq!(parse_ids("1, 2,3").unwrap(), [1, 2, 3]);
        assert!(format!("{:#}", parse_ids("1,x").unwrap_err()).contains("1,x"));
    }
}
