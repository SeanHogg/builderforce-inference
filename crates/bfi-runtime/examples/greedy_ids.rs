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
//!
//! With `--messages <JSON list of { role, content }>` the object also has `rendered`: those
//! messages as the GGUF's chat template renders them for a reply.
//!
//! `greedy_ids <gguf> --tensor-types` prints `{ tensor name: type name }` from the header instead,
//! `greedy_ids <gguf> --tensor-values a,b` `{ tensor name: values }`, SAMPLED of each as f32, and
//! `greedy_ids <gguf> --weights` how many elements its tensors have in all.

use std::sync::Arc;

use anyhow::{anyhow, bail, Context};
use bfi_core::CpuBackend;
use bfi_gguf::{lookup_type, GgufFile, ModelHeader};
use bfi_models::{load_model, Logits, Model, SeqState};
use bfi_runtime::{render_prompt, ChatMessage, Tokenizer};

/// Elements `--tensor-values` prints of a tensor, spread evenly from its first to its last.
const SAMPLED: usize = 256;

struct Args {
    gguf: String,
    prompt: String,
    ids: Option<Vec<u32>>,
    n: usize,
    force: Vec<u32>,
    /// Per forced id, the ids whose log-probabilities to print.
    candidates: Vec<Vec<u32>>,
    messages: Vec<ChatMessage>,
}

/// `[{ "role": .., "content": .. }, ..]`, both strings.
fn parse_messages(json: &str) -> anyhow::Result<Vec<ChatMessage>> {
    let list: Vec<std::collections::HashMap<String, String>> = serde_json::from_str(json)?;
    list.into_iter()
        .map(|mut m| {
            let mut field = |key: &str| m.remove(key).ok_or_else(|| anyhow!("a message has no {key:?}"));
            Ok(ChatMessage { role: field("role")?, content: field("content")? })
        })
        .collect()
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
    let mut messages = Vec::new();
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
            "--messages" => messages = parse_messages(&value()?).context("--messages")?,
            "-n" => n = value()?.parse().context("-n")?,
            other => bail!("unknown flag {other}"),
        }
    }
    let prompt = prompt.ok_or_else(|| anyhow!("--prompt is required"))?;
    if force.len() != candidates.len() {
        bail!("--force has {} ids but --candidates has {} steps", force.len(), candidates.len());
    }
    Ok(Args { gguf, prompt, ids, n, force, candidates, messages })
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

/// Every tensor's type by name; an id this build has no type for is `type <id>`.
fn tensor_types(header: &ModelHeader) -> serde_json::Value {
    let name = |id: u32| lookup_type(id).map_or_else(|| format!("type {id}"), |t| t.name.to_ascii_uppercase());
    header.tensors.iter().map(|t| (t.name.clone(), serde_json::Value::from(name(t.ggml_type)))).collect()
}

/// SAMPLED elements of the tensor `name`, or all of a smaller one, as f32. Only their blocks are read.
fn sampled_values(file: &GgufFile, name: &str) -> anyhow::Result<Vec<f32>> {
    let (ty, bytes) = (file.tensor_type(name)?, file.tensor_bytes(name)?);
    let elems = file.tensor_info(name)?.n_elems() as usize;
    let count = SAMPLED.min(elems);
    let mut block = vec![0f32; ty.block_elems];
    (0..count)
        .map(|i| {
            let at = i * (elems - 1) / (count - 1).max(1);
            let start = at / ty.block_elems * ty.block_bytes;
            let packed = bytes.get(start..start + ty.block_bytes).ok_or_else(|| anyhow!("{name} ends before element {at}"))?;
            (ty.dequant_row)(packed, &mut block);
            Ok(block[at % ty.block_elems])
        })
        .collect()
}

/// The elements of every tensor together.
fn weights(header: &ModelHeader) -> u64 {
    header.tensors.iter().map(|t| t.n_elems()).sum()
}

/// What `--tensor-types`, `--weights` and `--tensor-values` print; None without any of them.
fn tensor_report(args: &[&str]) -> anyhow::Result<Option<serde_json::Value>> {
    let header = |gguf: &str| ModelHeader::open(gguf).with_context(|| format!("open {gguf}"));
    Ok(match args {
        [gguf, "--tensor-types"] => Some(tensor_types(&header(gguf)?)),
        [gguf, "--weights"] => Some(weights(&header(gguf)?).into()),
        [gguf, "--tensor-values", names] => {
            let file = GgufFile::open(gguf).with_context(|| format!("open {gguf}"))?;
            let values: anyhow::Result<serde_json::Map<_, _>> =
                names.split(',').map(|name| Ok((name.to_string(), sampled_values(&file, name)?.into()))).collect();
            Some(values?.into())
        }
        _ => None,
    })
}

fn main() -> anyhow::Result<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if let Some(report) = tensor_report(&argv.iter().map(String::as_str).collect::<Vec<_>>())? {
        println!("{report}");
        return Ok(());
    }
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
    let rendered = (!args.messages.is_empty()).then(|| render_prompt(tokenizer.model_chat_template(), &args.messages));
    let out = serde_json::json!({
        "rendered": rendered,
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
    use std::collections::BTreeMap;

    use bfi_gguf::writer::{write_gguf, TensorWrite};
    use bfi_gguf::{BLOCK_Q8_0_BYTES, TYPE_F32, TYPE_Q8_0};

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
    fn tensor_types_are_named_by_tensor() {
        let write = |name: &str, id: u32, bytes: usize| TensorWrite {
            name: name.into(),
            dims: vec![32],
            ty: lookup_type(id).unwrap(),
            data: vec![0; bytes],
        };
        let tensors = [write("a.weight", TYPE_Q8_0, BLOCK_Q8_0_BYTES), write("b.weight", TYPE_F32, 128)];
        let mut header = ModelHeader::from_bytes(&write_gguf(&BTreeMap::new(), &tensors).unwrap()).unwrap();
        assert_eq!(tensor_types(&header), serde_json::json!({ "a.weight": "Q8_0", "b.weight": "F32" }));
        assert_eq!(weights(&header), 64);
        header.tensors[0].ggml_type = 9999;
        assert_eq!(tensor_types(&header)["a.weight"], "type 9999");
    }

    #[test]
    fn sampled_values_are_the_dequantized_elements_from_first_to_last() {
        let values: Vec<u8> = (0..1024).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let tensors = [
            TensorWrite { name: "f".into(), dims: vec![1024], ty: lookup_type(TYPE_F32).unwrap(), data: values },
            // one block: scale 0.5, then the codes 0..32
            TensorWrite {
                name: "q".into(),
                dims: vec![32],
                ty: lookup_type(TYPE_Q8_0).unwrap(),
                data: [vec![0x00, 0x38], (0..32).collect::<Vec<u8>>()].concat(),
            },
        ];
        let file = GgufFile::from_bytes("t.gguf", write_gguf(&BTreeMap::new(), &tensors).unwrap()).unwrap();
        let f = sampled_values(&file, "f").unwrap();
        assert_eq!((f.len(), f[0], f[SAMPLED - 1]), (SAMPLED, 0.0, 1023.0));
        assert_eq!(sampled_values(&file, "q").unwrap(), (0..32).map(|i| i as f32 * 0.5).collect::<Vec<_>>());
        assert!(sampled_values(&file, "missing").is_err());
    }

    #[test]
    fn messages_parse_or_name_the_missing_field() {
        let one = ChatMessage { role: "user".into(), content: "hi".into() };
        assert_eq!(parse_messages(r#"[{"role":"user","content":"hi"}]"#).unwrap(), [one]);
        assert!(format!("{:#}", parse_messages(r#"[{"role":"user"}]"#).unwrap_err()).contains("content"));
    }

    #[test]
    fn id_lists_parse_or_name_the_bad_one() {
        assert_eq!(parse_ids("1, 2,3").unwrap(), [1, 2, 3]);
        assert!(format!("{:#}", parse_ids("1,x").unwrap_err()).contains("1,x"));
    }
}
