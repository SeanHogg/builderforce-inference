//! Embeddings from bfi, for the llama.cpp comparison (`bench/embed-parity.mjs`):
//!
//! `cargo run --release -p bfi-runtime --example embed_ids -- <gguf> <texts.json>`
//!
//! `texts.json` is a list of strings. Prints one JSON line per text: `ids`, the tokens that were
//! embedded (the end token included), `embedding`, and `ms`, the time of the forward pass.

use std::sync::Arc;
use std::time::Instant;

use anyhow::Context;
use bfi_core::CpuBackend;
use bfi_gguf::GgufFile;
use bfi_models::{embed_ids, embed_input_ids, load_model, SeqState};
use bfi_runtime::Tokenizer;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [gguf, texts] = args.as_slice() else { anyhow::bail!("usage: embed_ids <gguf> <texts.json>") };
    let texts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(texts).with_context(|| format!("read {texts}"))?)?;
    let file = GgufFile::open(std::path::Path::new(gguf)).with_context(|| format!("open {gguf}"))?;
    let tokenizer = Tokenizer::from_header(file.header())?;
    let model = load_model(&file, Arc::new(CpuBackend))?;
    for text in &texts {
        let ids = embed_input_ids(&tokenizer.encode(text, false)?, tokenizer.eos(), model.n_ctx());
        let mut layout = model.state_layout();
        layout.n_ctx = ids.len();
        let mut state = SeqState::allocate(&layout);
        let start = Instant::now();
        let embedding = embed_ids(model.as_ref(), &ids, &mut state)?;
        let ms = start.elapsed().as_millis() as u64;
        println!("{}", serde_json::json!({ "ids": ids, "embedding": embedding, "ms": ms }));
    }
    Ok(())
}
