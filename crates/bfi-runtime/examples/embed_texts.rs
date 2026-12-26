//! bfi's embeddings of a list of texts, for the comparison with llama.cpp (`bench/embed-parity.mjs`):
//!
//! `cargo run --release -p bfi-runtime --example embed_texts -- <gguf> <texts.json> <out.jsonl>`
//!
//! `texts.json` is a JSON list of strings. The output has a line per text, in that order:
//! `ids`, the tokens read, `cut_tokens`, how many of the text's were not, `vector`, and `ms`, the
//! time from the text to the vector.

use std::io::Write;
use std::time::Instant;

use anyhow::Context;
use bfi_runtime::Engine;

fn embed_line(engine: &Engine, text: &str) -> anyhow::Result<serde_json::Value> {
    let start = Instant::now();
    let (vector, read) = engine.embed_counted_cut(text)?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    Ok(serde_json::json!({ "ids": read.ids, "cut_tokens": read.cut, "vector": vector, "ms": ms }))
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [gguf, texts, out] = args.as_slice() else {
        anyhow::bail!("usage: embed_texts <gguf> <texts.json> <out.jsonl>");
    };
    let read = std::fs::read_to_string(texts).with_context(|| format!("read {texts}"))?;
    let list: Vec<String> = serde_json::from_str(&read).with_context(|| format!("parse {texts}"))?;
    let engine = Engine::load(gguf)?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(out).with_context(|| format!("create {out}"))?);
    for (i, text) in list.iter().enumerate() {
        writeln!(file, "{}", embed_line(&engine, text).with_context(|| format!("text {i}"))?)?;
    }
    file.flush()?;
    Ok(())
}
