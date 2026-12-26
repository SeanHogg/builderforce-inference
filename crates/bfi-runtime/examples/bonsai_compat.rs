//! bfi's embeddings of a list of texts, built from two revisions to compare them
//! (`bench/bonsai-compat.mjs`). CI copies this file into the older checkout, so it uses only
//! `Engine::load` and `Engine::embed_counted`.
//!
//! `cargo run --release -p bfi-runtime --example bonsai_compat -- <gguf> <texts.json> <out.jsonl>`
//!
//! `texts.json` is a JSON list of strings. The output has a line per text, in that order: `text`,
//! `tokens`, how many were read, and `vector` (a value that is not finite is written as null).
//! Each line is written as soon as it is made, so a run that fails leaves the ones before.

use std::io::Write;

use anyhow::Context;
use bfi_runtime::Engine;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [gguf, texts, out] = args.as_slice() else {
        anyhow::bail!("usage: bonsai_compat <gguf> <texts.json> <out.jsonl>");
    };
    let read = std::fs::read_to_string(texts).with_context(|| format!("read {texts}"))?;
    let list: Vec<String> = serde_json::from_str(&read).with_context(|| format!("parse {texts}"))?;
    let engine = Engine::load(gguf)?;
    let mut file = std::fs::File::create(out).with_context(|| format!("create {out}"))?;
    for (i, text) in list.iter().enumerate() {
        let (vector, tokens) = engine.embed_counted(text).with_context(|| format!("text {i}"))?;
        writeln!(file, "{}", serde_json::json!({ "text": text, "tokens": tokens, "vector": vector }))?;
    }
    Ok(())
}
