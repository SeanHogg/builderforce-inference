//! bfi's embeddings of a list of texts, for the comparison with llama.cpp (`bench/embed-parity.mjs`):
//!
//! `cargo run --release -p bfi-runtime --example embed_texts -- <gguf> <texts.json> <out.jsonl>`
//!
//! `texts.json` is a JSON list of strings. The output has a line per text, in that order:
//! `ids`, the tokens read, `cut_tokens`, how many of the text's were not, `vector`, and `ms`, the
//! time from the text to the vector.
//!
//! `BFI_THREADS`, when set, is the thread count the run has: a value that is not a positive
//! integer, or a count the pool does not run, fails before the model is read.

use std::ffi::OsStr;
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

/// The count `BFI_THREADS` asks for; None when it is unset. Any other value that is no positive
/// integer is refused: the pool would silently run another count.
fn asked_threads(value: Option<&OsStr>) -> anyhow::Result<Option<usize>> {
    let Some(value) = value else { return Ok(None) };
    let count = value.to_str().and_then(|s| s.trim().parse::<usize>().ok()).filter(|&n| n > 0);
    count.map(Some).with_context(|| format!("BFI_THREADS is {value:?}, not a positive integer"))
}

/// Fails when the pool runs another count than the one asked for (clamped, or built before).
fn check_threads(asked: Option<usize>, running: usize) -> anyhow::Result<()> {
    if let Some(asked) = asked {
        anyhow::ensure!(asked == running, "BFI_THREADS asks for {asked} threads, the pool runs {running}");
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [gguf, texts, out] = args.as_slice() else {
        anyhow::bail!("usage: embed_texts <gguf> <texts.json> <out.jsonl>");
    };
    let asked = asked_threads(std::env::var_os("BFI_THREADS").as_deref())?;
    let threads = bfi_core::init_global_pool();
    check_threads(asked, threads)?;
    eprintln!("threads {threads}");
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

#[cfg(test)]
mod tests {
    use super::*;

    fn asked(value: &str) -> anyhow::Result<Option<usize>> {
        asked_threads(Some(OsStr::new(value)))
    }

    #[test]
    fn an_unset_count_asks_for_none() {
        assert_eq!(asked_threads(None).unwrap(), None);
    }

    #[test]
    fn counts_of_1_2_and_4_are_taken() {
        for n in [1, 2, 4] {
            assert_eq!(asked(&n.to_string()).unwrap(), Some(n));
        }
        assert_eq!(asked(" 4 ").unwrap(), Some(4));
    }

    #[test]
    fn regression_an_invalid_count_is_refused() {
        for value in ["", " ", "0", "-1", "1.5", "four", "99999999999999999999999"] {
            assert!(asked(value).is_err(), "{value:?}");
        }
    }

    #[test]
    fn regression_the_pool_must_run_the_count_asked_for() {
        assert!(check_threads(None, 8).is_ok());
        assert!(check_threads(Some(2), 2).is_ok());
        assert!(check_threads(Some(4), 2).is_err());
        assert!(check_threads(Some(1), 8).is_err());
    }
}
