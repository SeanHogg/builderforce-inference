//! Whether an adapter merged at load gives what the same adapter gives when it was merged into
//! the base before conversion (scripts/lora-check.py makes the three files):
//!
//!   cargo run --release -p bfi-models --example lora_parity -- <base.gguf> <adapter dir> <merged.gguf> <id,id,…>
//!
//! or, for a base no adapter can be merged into beforehand, what llama.cpp gives with the adapter
//! (scripts/lora-folded.mjs):
//!
//!   cargo run --release -p bfi-models --example lora_parity -- <base.gguf> <adapter dir> --reference <file>
//!
//! The file's first line is the prompt's ids, each line after it one token's most likely ids
//! with their log-probabilities, best first: `7:-0.1 9:-2.5`.
//!
//! After the prompt ids, 32 tokens: those the reference chooses are fed to every run. Each
//! loader must choose the same ones, and stay within [`TOLERANCE`] of the way from the base's
//! logits to the reference's. The files are f32, so only the order of the sums differs.

use std::path::Path;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use bfi_core::{Backend, CpuBackend, DType};
use bfi_gguf::{GgufFile, StreamedTensor};
use bfi_models::{load_model_with, LoraAdapter, StreamLoader};

const TOKENS: usize = 32;
const TOLERANCE: f32 = 0.01;

/// The logits after the prompt and after each of the tokens fed.
type Steps = Vec<Vec<f32>>;

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold(0, |best, (i, x)| if *x > v[best] { i } else { best }) as u32
}

/// `TOKENS` steps after `prompt`, feeding `forced`, or what the run itself chooses.
fn steps(prompt: &[u32], forced: Option<&[u32]>, mut forward: impl FnMut(&[u32]) -> Result<Vec<f32>>) -> Result<Steps> {
    let mut out = vec![forward(prompt)?];
    while out.len() < TOKENS {
        let next = match forced {
            Some(ids) => ids[out.len() - 1],
            None => argmax(&out[out.len() - 1]),
        };
        out.push(forward(&[next])?);
    }
    Ok(out)
}

/// By the file loader (the `bfi` CLI and server).
fn from_file(gguf: &GgufFile, adapter: Option<&LoraAdapter>, prompt: &[u32], forced: Option<&[u32]>) -> Result<Steps> {
    let model = load_model_with(gguf, Arc::new(CpuBackend), adapter)?;
    let mut state = model.new_state(prompt.len() + TOKENS)?;
    steps(prompt, forced, |ids| {
        let pos: Vec<i32> = (state.n..state.n + ids.len()).map(|p| p as i32).collect();
        Ok(model.forward(ids, &pos, &mut state)?.values)
    })
}

/// By the streaming loader (`BfiEngine`'s CPU backend).
fn streamed(gguf: &GgufFile, adapter: &LoraAdapter, prompt: &[u32], forced: &[u32]) -> Result<Steps> {
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let mut loader = StreamLoader::new_adapted(backend, gguf.header(), Some(Arc::new(adapter.clone())))?;
    for info in &gguf.header().tensors {
        loader.accept(StreamedTensor { info: info.clone(), bytes: gguf.tensor_bytes(&info.name)?.to_vec() })?;
    }
    let mut session = loader.finish(prompt.len() + TOKENS, DType::F32)?;
    steps(prompt, Some(forced), |ids| session.forward(ids))
}

/// The answer to compare with.
enum Reference {
    Merged(Steps),
    /// Per step, the log-probabilities of some ids, the most likely first.
    Listed(Vec<Vec<(usize, f32)>>),
}

impl Reference {
    fn read(lines: std::str::Lines) -> Result<Self> {
        let pair = |entry: &str| {
            let (id, log_prob) = entry.split_once(':').context("id:log-probability")?;
            Ok((id.parse()?, log_prob.parse()?))
        };
        let steps = lines.map(|line| line.split(' ').map(pair).collect()).collect::<Result<Vec<Vec<_>>>>()?;
        ensure!(steps.len() == TOKENS, "{} steps instead of {TOKENS}", steps.len());
        Ok(Self::Listed(steps))
    }

    fn ids(&self) -> Vec<u32> {
        match self {
            Self::Merged(steps) => steps.iter().map(|l| argmax(l)).collect(),
            Self::Listed(steps) => steps.iter().map(|l| l[0].0 as u32).collect(),
        }
    }

    /// The largest difference of a logit of `got` over all steps. Listed ones are compared by
    /// how far they are below the first, where a log-probability and a logit differ alike.
    fn apart(&self, got: &Steps) -> f32 {
        match self {
            Self::Merged(want) => apart(got, want),
            Self::Listed(want) => {
                let below = |(got, want): (&Vec<f32>, &Vec<(usize, f32)>)| {
                    let (best, log_prob) = want[0];
                    want.iter().map(|&(id, l)| ((got[id] - got[best]) - (l - log_prob)).abs()).fold(0.0, f32::max)
                };
                got.iter().zip(want).map(below).fold(0.0, f32::max)
            }
        }
    }
}

/// The largest difference of a logit over all steps.
fn apart(a: &Steps, b: &Steps) -> f32 {
    a.iter().zip(b).flat_map(|(a, b)| a.iter().zip(b)).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [base, adapter, merged, last] = args.as_slice() else {
        anyhow::bail!("usage: lora_parity <base.gguf> <adapter dir> (<merged.gguf> <id,id,…> | --reference <file>)");
    };
    let listed = if merged == "--reference" { Some(std::fs::read_to_string(last).context("the reference")?) } else { None };
    let mut lines = listed.as_deref().unwrap_or(last).lines();
    let ids = lines.next().context("no prompt ids")?;
    let prompt = ids.split(',').map(|id| id.trim().parse::<u32>()).collect::<Result<Vec<_>, _>>().context("ids")?;
    let base = GgufFile::open(base)?;
    let adapter = LoraAdapter::from_dir(Path::new(adapter))?;

    let want = match listed {
        Some(_) => Reference::read(lines)?,
        None => Reference::Merged(from_file(&GgufFile::open(merged)?, None, &prompt, None)?),
    };
    let ids = want.ids();
    let effect = want.apart(&from_file(&base, None, &prompt, Some(&ids))?);
    println!("{} targets; the adapter moves a logit by up to {effect}; the reference chooses {ids:?}", adapter.len());
    ensure!(effect > 0.1, "the adapter changes too little to be seen");

    let runs = [
        ("file loader", from_file(&base, Some(&adapter), &prompt, Some(&ids))?),
        ("streaming loader", streamed(&base, &adapter, &prompt, &ids)?),
    ];
    for (name, got) in &runs {
        let off = want.apart(got);
        let same = got.iter().zip(&ids).filter(|(l, id)| argmax(l) == **id).count();
        println!("{name}: {same}/{TOKENS} tokens the same, logits up to {off} apart ({:.4}% of the effect)", 100.0 * off / effect);
        ensure!(same == TOKENS && off <= TOLERANCE * effect, "{name}: not the reference's answer");
    }
    Ok(())
}
