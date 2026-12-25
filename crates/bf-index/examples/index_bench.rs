//! What an index with embeddings costs, by size (.github/workflows/index-bench.yml runs it
//! on two commits):
//!
//! `cargo run --release -p bf-index --example index_bench -- <dir> <chunks>`
//!
//! Makes a workspace of `chunks` one-function files in `dir`, unless it is there, and prints
//! one Markdown row. The vectors have the width of Bonsai 4B's and cost next to nothing.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use bf_index::{Embedder, Index};

const WIDTH: usize = 2560;

struct Hashed;

impl Embedder for Hashed {
    fn fingerprint(&self) -> String {
        "bench".into()
    }
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let vector = |t: &String| {
            let mut bytes = vec![0u8; WIDTH];
            blake3::Hasher::new().update(t.as_bytes()).finalize_xof().fill(&mut bytes);
            bytes.iter().map(|b| (f32::from(*b) - 127.5) / 3700.0).collect()
        };
        Ok(texts.iter().map(vector).collect())
    }
}

fn ms<T>(f: impl FnOnce() -> Result<T>) -> Result<(f64, T)> {
    let start = Instant::now();
    let value = f()?;
    Ok((start.elapsed().as_secs_f64() * 1e3, value))
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

fn source(i: usize) -> String {
    let lines: String = (0..20).map(|l| format!("  const step{l} = load{i}(input, {l}) + offset{l};\n")).collect();
    format!("export function handler{i}(input: string) {{\n{lines}  return step0;\n}}\n")
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(args.get(1).context("no directory")?);
    let chunks: usize = args.get(2).context("no number of chunks")?.parse()?;
    let (root, db) = (dir.join("src"), dir.join("index.db"));
    for i in 0..chunks {
        let file = root.join(format!("d{}/f{i}.ts", i / 500));
        if !file.exists() {
            std::fs::create_dir_all(file.parent().unwrap())?;
            std::fs::write(file, source(i))?;
        }
    }
    let root = std::fs::canonicalize(root)?;
    let open = || Index::open(&root, &db, Some(Arc::new(Hashed)));

    let index = open()?;
    index.scan()?;
    let (fill, embedded) = ms(|| index.embed_pending())?;
    drop(index);
    let size: u64 = ["index.db", "index.db-wal"].iter().filter_map(|f| std::fs::metadata(dir.join(f)).ok()).map(|m| m.len()).sum();

    let query = |index: &Index| index.search("where does the handler load the input", 10, None);
    let (mut opened, mut first, mut warm) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..5 {
        let (t, index) = ms(open)?;
        opened.push(t);
        first.push(ms(|| query(&index))?.0);
        for _ in 0..5 {
            warm.push(ms(|| query(&index))?.0);
        }
    }
    let index = open()?;
    // Another thread asks for the lock that a search takes: how long is it kept waiting?
    let done = AtomicBool::new(false);
    let (check, waited) = std::thread::scope(|s| -> Result<(f64, f64)> {
        let asking = s.spawn(|| {
            let mut longest = 0f64;
            while !done.load(Ordering::SeqCst) {
                let _ = ms(|| Ok(index.status())).map(|(t, _)| longest = longest.max(t));
                std::thread::sleep(Duration::from_micros(200));
            }
            longest
        });
        let check = ms(|| index.embed_pending());
        done.store(true, Ordering::SeqCst);
        Ok((check?.0, asking.join().expect("the asking thread")))
    })?;
    let again = ms(|| index.embed_pending())?.0;
    let status = median((0..5).map(|_| ms(|| Ok(index.status())).map(|(t, _)| t)).collect::<Result<_>>()?);
    // One file changes, as the watcher handles it.
    let file = root.join("d0/f0.ts");
    std::fs::write(&file, format!("{}// {fill}\n", source(0)))?;
    let change = ms(|| {
        index.reindex_paths(&[file.clone()])?;
        index.embed_pending()
    })?
    .0;
    println!(
        "| {} | {embedded} | {:.1} | {fill:.0} | {:.1} | {:.1} | {:.1} | {check:.1} | {waited:.1} | {again:.1} | {status:.1} | {change:.1} |",
        index.status().chunks,
        size as f64 / 1e6,
        median(opened),
        median(first),
        median(warm),
    );
    Ok(())
}
