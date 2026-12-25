//! What it costs to delete an unused recipe's vectors, and how long a search waits meanwhile:
//!
//! `cargo run --release -p bf-index --example clean_up_bench -- <dir> <chunks>`

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use bf_index::{Embedder, Index};

struct Fixed(&'static str);

impl Embedder for Fixed {
    fn fingerprint(&self) -> String {
        self.0.into()
    }
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| vec![1.0 / (1 + t.len()) as f32; 2560]).collect())
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(args.get(1).context("no directory")?);
    let chunks: usize = args.get(2).context("no number of chunks")?.parse()?;
    let (root, db) = (dir.join("src"), dir.join("index.db"));
    for i in 0..chunks {
        let sub = root.join(format!("d{}", i / 500));
        std::fs::create_dir_all(&sub)?;
        std::fs::write(sub.join(format!("f{i}.ts")), format!("export function handler{i}() {{\n  return {i};\n}}\n"))?;
    }
    let root = std::fs::canonicalize(root)?;
    for recipe in ["other", "mine"] {
        let index = Index::open(&root, &db, Some(Arc::new(Fixed(recipe))))?;
        index.scan()?;
        index.embed_pending()?;
    }
    let sql = rusqlite::Connection::open(&db)?;
    sql.execute("UPDATE recipes SET used_at = used_at - 3000000 WHERE fingerprint = 'other'", [])?;
    let size = || -> Result<f64> {
        sql.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))?;
        Ok(std::fs::metadata(&db)?.len() as f64 / 1e6)
    };
    let index = Index::open(&root, &db, Some(Arc::new(Fixed("mine"))))?;
    index.scan()?;
    index.embed_pending()?;
    let before = size()?;
    index.search("handler7", 5, None)?;

    let done = AtomicBool::new(false);
    let (seconds, longest) = std::thread::scope(|s| -> Result<(f64, f64)> {
        let searches = s.spawn(|| {
            let mut longest = 0f64;
            while !done.load(Ordering::SeqCst) {
                let start = Instant::now();
                let _ = index.search("handler7", 5, None);
                longest = longest.max(start.elapsed().as_secs_f64() * 1e3);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            longest
        });
        let start = Instant::now();
        let cleaned = index.clean_up();
        let seconds = start.elapsed().as_secs_f64();
        done.store(true, Ordering::SeqCst);
        cleaned?;
        Ok((seconds, searches.join().expect("the searching thread")))
    })?;
    let deleted = size()?;
    // The free space is given back in a round of its own, once nobody else has written.
    index.clean_up()?;
    let start = Instant::now();
    index.clean_up()?;
    let vacuum = start.elapsed().as_secs_f64();
    let left: i64 = sql.query_row("SELECT COUNT(*) FROM vectors", [], |r| r.get(0))?;
    println!("| {chunks} | {left} | {seconds:.2} | {longest:.0} | {vacuum:.2} | {before:.1} | {deleted:.1} | {:.1} |", size()?);
    Ok(())
}
