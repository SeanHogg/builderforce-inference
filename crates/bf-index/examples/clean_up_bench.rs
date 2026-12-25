//! What it costs to delete an unused recipe's vectors and to shrink the file, how long a
//! search waits meanwhile, and how long another process cannot write:
//!
//! `cargo run --release -p bf-index --example clean_up_bench -- <dir> <chunks> [old]`
//!
//! `old`: in a file that an old release made.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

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

/// Ask for the write lock every millisecond, as another process would. Returns the longest
/// time in ms that it was refused.
fn longest_refusal(db: &Path, done: &AtomicBool) -> Result<f64> {
    let conn = rusqlite::Connection::open(db)?;
    conn.busy_timeout(Duration::ZERO)?;
    let (mut longest, mut since) = (0f64, None);
    while !done.load(Ordering::SeqCst) {
        let asked = Instant::now();
        match conn.execute_batch("BEGIN IMMEDIATE") {
            Ok(()) => {
                if let Some(since) = since.take() {
                    longest = longest.max(asked.duration_since(since).as_secs_f64() * 1e3);
                }
                conn.execute_batch("ROLLBACK")?;
            }
            Err(_) => {
                since.get_or_insert(asked);
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(longest)
}

/// Time `work` in seconds, beside the longest refusal meanwhile.
fn locked<T>(db: &Path, work: impl FnOnce() -> Result<T>) -> Result<(f64, f64)> {
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        let asking = s.spawn(|| longest_refusal(db, &done));
        std::thread::sleep(Duration::from_millis(20));
        let start = Instant::now();
        let worked = work();
        let seconds = start.elapsed().as_secs_f64();
        std::thread::sleep(Duration::from_millis(20));
        done.store(true, Ordering::SeqCst);
        worked?;
        Ok((seconds, asking.join().expect("the asking thread")?))
    })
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
    if args.get(3).is_some_and(|a| a == "old") {
        rusqlite::Connection::open(&db)?.execute_batch("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)")?;
    }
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
    let ((seconds, refused), longest) = std::thread::scope(|s| -> Result<((f64, f64), f64)> {
        let searches = s.spawn(|| {
            let mut longest = 0f64;
            while !done.load(Ordering::SeqCst) {
                let start = Instant::now();
                let _ = index.search("handler7", 5, None);
                longest = longest.max(start.elapsed().as_secs_f64() * 1e3);
                std::thread::sleep(Duration::from_millis(5));
            }
            longest
        });
        let cleaned = locked(&db, || index.clean_up());
        done.store(true, Ordering::SeqCst);
        Ok((cleaned?, searches.join().expect("the searching thread")))
    })?;
    let deleted = size()?;
    // An old file is written anew in a round of its own, once nobody else has written.
    index.clean_up()?;
    let (vacuum, vacuum_refused) = locked(&db, || index.clean_up())?;
    let left: i64 = sql.query_row("SELECT COUNT(*) FROM vectors", [], |r| r.get(0))?;
    println!(
        "| {chunks} | {left} | {before:.1} | {seconds:.2} | {refused:.0} | {longest:.0} | {deleted:.1} | {vacuum:.2} | {vacuum_refused:.0} | {:.1} |",
        size()?
    );
    Ok(())
}
