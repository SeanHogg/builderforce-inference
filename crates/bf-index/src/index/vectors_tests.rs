//! An index beside other processes, and what its clean-up leaves.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize};

use super::*;
use crate::embed::stub::HashEmbedder;
use crate::embed::Embedder;
use crate::index::now;
use crate::store::Store;

pub(in crate::index) const MINE: &str = "test/hash-64";
const OTHER: &str = "other";
pub(in crate::index) const DAY: i64 = 24 * 3600;
const LEGACY: &str = "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL";

pub(in crate::index) fn open(dir: &Path, embedder: impl Embedder + 'static) -> Index {
    let index = Index::open(dir, &dir.join("i.db"), Some(Arc::new(embedder))).unwrap();
    index.scan().unwrap();
    index
}

pub(in crate::index) fn sql(dir: &Path) -> rusqlite::Connection {
    rusqlite::Connection::open(dir.join("i.db")).unwrap()
}

pub(in crate::index) fn write(dir: &Path, file: &str, name: &str) {
    fs::write(dir.join(file), format!("export function {name}() {{}}\n")).unwrap();
}

/// An index of `files` files, with vectors of its own, of another recipe, and in the
/// column of the old releases.
pub(in crate::index) fn three_sets(dir: &Path, files: usize) -> Index {
    (0..files).for_each(|i| write(dir, &format!("f{i}.ts"), &format!("name{i}")));
    let index = open(dir, HashEmbedder);
    index.embed_pending().unwrap();
    let mut store = Store::open(&dir.join("i.db")).unwrap();
    store.use_recipe(OTHER).unwrap();
    let chunks = store.unembedded(OTHER, 0, files).unwrap();
    let rows: Vec<_> = chunks.into_iter().map(|c| (c, vec![1.0; 2560])).collect();
    assert_eq!(store.set_embeddings(OTHER, &rows).unwrap(), files);
    sql(dir).execute("UPDATE chunks SET embedding = zeroblob(10240)", []).unwrap();
    index
}

/// A file that an old release made: it gives no page back until it is written anew.
pub(in crate::index) fn old_file(dir: &Path) {
    sql(dir).execute_batch("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)").unwrap();
    assert_eq!(pragma(dir, "auto_vacuum"), "0");
}

pub(in crate::index) fn pragma(dir: &Path, name: &str) -> String {
    let value = sql(dir).query_row(&format!("PRAGMA {name}"), [], |r| r.get::<_, rusqlite::types::Value>(0)).unwrap();
    match value {
        rusqlite::types::Value::Integer(n) => n.to_string(),
        rusqlite::types::Value::Text(s) => s,
        other => panic!("{other:?}"),
    }
}

/// The vectors that are left: own, of the other recipe, in the old releases' column.
pub(in crate::index) fn left(dir: &Path) -> [usize; 3] {
    let store = Store::open(&dir.join("i.db")).unwrap();
    let legacy = sql(dir).query_row(LEGACY, [], |r| r.get(0)).unwrap();
    [store.embedded(MINE).unwrap(), store.embedded(OTHER).unwrap(), legacy]
}

#[test]
fn a_service_that_stays_open_keeps_its_vectors_and_clears_the_unused_ones() {
    let dir = tempfile::tempdir().unwrap();
    let index = three_sets(dir.path(), 1);
    let start = now();
    for day in 0..=30 {
        index.clean_up_at(start + day * DAY).unwrap();
        let unused = usize::from(day <= 14);
        assert_eq!(left(dir.path()), [1, unused, unused], "day {day}");
    }
}

#[test]
fn regression_an_old_release_that_still_embeds_keeps_its_column() {
    // regression: the time ran from the first sight of the column, whoever used it since.
    let dir = tempfile::tempdir().unwrap();
    let index = three_sets(dir.path(), 1);
    let start = now();
    for day in 0..=40 {
        if day == 10 {
            // The old release indexes a new file and embeds it, with the statements it has.
            sql(dir.path())
                .execute_batch(
                    "INSERT INTO files VALUES('new.ts', 'h', 'typescript', 1);
                     INSERT INTO chunks(path, start_line, end_line, symbol, kind, text) VALUES('new.ts', 1, 1, NULL, 'x', 'new');
                     UPDATE chunks SET embedding = zeroblob(8) WHERE path = 'new.ts';",
                )
                .unwrap();
        }
        index.clean_up_at(start + day * DAY).unwrap();
        let theirs = if day < 10 { 1 } else if day <= 24 { 2 } else { 0 };
        assert_eq!(left(dir.path())[2], theirs, "day {day}");
    }
}

/// A model whose file is not there until `ready`.
struct Late(Arc<AtomicBool>);

impl Embedder for Late {
    fn fingerprint(&self) -> String {
        if self.0.load(Ordering::SeqCst) { HashEmbedder.fingerprint() } else { String::new() }
    }
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if !self.0.load(Ordering::SeqCst) {
            bail!("no model file");
        }
        HashEmbedder.embed(texts)
    }
}

#[test]
fn regression_an_index_without_a_recipe_deletes_nothing() {
    // regression: an unreadable model's index deleted that model's own vectors after 14 days.
    let dir = tempfile::tempdir().unwrap();
    drop(three_sets(dir.path(), 1));
    let ready = Arc::new(AtomicBool::new(false));
    let late = open(dir.path(), Late(ready.clone()));
    let bare = Index::open(dir.path(), &dir.path().join("i.db"), None).unwrap();
    let start = now();
    for day in 0..=30 {
        late.clean_up_at(start + day * DAY).unwrap();
        bare.clean_up_at(start + day * DAY).unwrap();
    }
    assert_eq!(left(dir.path()), [1, 1, 1]);

    assert!(late.embed_pending().is_err());
    ready.store(true, Ordering::SeqCst);
    late.embed_pending().unwrap();
    assert_eq!(late.status().embedded, 1, "the model is found without opening the index again");
}

#[test]
fn regression_the_watcher_takes_over_what_another_process_indexed_first() {
    // regression: an equal file hash meant nothing to do, so the new chunk got no vector,
    // and the vectors in memory stayed those of the old chunks.
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "a.ts", "alpha");
    let index = open(dir.path(), HashEmbedder);
    index.embed_pending().unwrap();
    index.search("alpha", 5, None).unwrap();
    let found = |name: &str| {
        let hits = index.search(name, 5, None).unwrap();
        hits.iter().any(|h| h.symbol.as_deref() == Some(name) && h.source == crate::search::Source::Hybrid)
    };

    // Another process of a new build, without an embedder.
    write(dir.path(), "a.ts", "beta");
    let file = [dir.path().join("a.ts")];
    let other = Index::open(dir.path(), &dir.path().join("i.db"), None).unwrap();
    assert_eq!(other.reindex_paths(&file).unwrap(), 1);
    index.follow(&file);
    assert_eq!((index.status().embedded, index.status().chunks), (1, 1));
    assert!(found("beta"), "by keyword and by meaning");

    // An old release: the statements it opens a file and replaces its chunks with.
    write(dir.path(), "a.ts", "gamma");
    let bytes = fs::read(&file[0]).unwrap();
    let old = sql(dir.path());
    old.execute_batch(
        "UPDATE chunks SET embedding = NULL;
         INSERT INTO meta(key, value) VALUES('embedder', 'r1') ON CONFLICT(key) DO UPDATE SET value = excluded.value;
         DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE path = 'a.ts');
         DELETE FROM chunks WHERE path = 'a.ts'; DELETE FROM symbols WHERE path = 'a.ts';
         INSERT INTO chunks(path, start_line, end_line, symbol, kind, text)
            VALUES('a.ts', 1, 1, 'gamma', 'function', 'export function gamma() {}');
         INSERT INTO chunks_fts(rowid, symbol, path, body) SELECT id, 'gamma', 'a ts', 'export function gamma' FROM chunks;
         UPDATE chunks SET embedding = zeroblob(8);",
    )
    .unwrap();
    old.execute("UPDATE files SET hash = ?1 WHERE path = 'a.ts'", [blake3::hash(&bytes).to_hex().to_string()]).unwrap();
    index.follow(&file);
    assert_eq!((index.status().embedded, index.status().chunks), (1, 1));
    assert!(found("gamma"), "by keyword and by meaning");
}

#[test]
fn regression_a_stale_check_that_failed_is_done_again() {
    // regression: the check was marked as done before it ran.
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "a.ts", "alpha");
    open(dir.path(), HashEmbedder).embed_pending().unwrap();
    let conn = sql(dir.path());
    conn.execute("UPDATE chunks SET text = 'changed'", []).unwrap();
    let index = Index::open(dir.path(), &dir.path().join("i.db"), Some(Arc::new(HashEmbedder))).unwrap();
    conn.execute_batch("CREATE TRIGGER refuse BEFORE DELETE ON vectors BEGIN SELECT RAISE(ABORT, 'refused'); END").unwrap();
    assert!(index.embed_pending().unwrap_err().to_string().contains("refused"));
    conn.execute_batch("DROP TRIGGER refuse").unwrap();
    assert_eq!(index.embed_pending().unwrap(), 1, "the changed chunk is found this time");
}

/// An embedder during whose first `left` calls every chunk gets another text.
struct Overtaken {
    dir: std::path::PathBuf,
    left: Arc<AtomicUsize>,
}

impl Embedder for Overtaken {
    fn fingerprint(&self) -> String {
        HashEmbedder.fingerprint()
    }
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let left = self.left.load(Ordering::SeqCst);
        if left > 0 {
            self.left.store(left - 1, Ordering::SeqCst);
            sql(&self.dir).execute("UPDATE chunks SET text = 'text ' || ?1", [left])?;
        }
        HashEmbedder.embed(texts)
    }
}

#[test]
fn regression_a_text_that_changed_while_it_was_embedded_is_embedded_again() {
    // regression: a pass that stored nothing was taken for the end, with the chunk pending.
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "a.ts", "alpha");
    let left = Arc::new(AtomicUsize::new(100));
    let index = open(dir.path(), Overtaken { dir: dir.path().into(), left: left.clone() });
    let error = index.embed_pending().unwrap_err().to_string();
    assert!(error.contains("changed while they were embedded"), "{error}");
    assert_eq!(left.load(Ordering::SeqCst), 100 - PASSES_IN_VAIN, "and it does not go on for ever");

    left.store(1, Ordering::SeqCst);
    assert_eq!(index.embed_pending().unwrap(), 1);
    assert_eq!(index.status().phase, crate::index::Phase::Ready);
}

#[test]
fn a_closed_index_embeds_no_more() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "a.ts", "alpha");
    let index = open(dir.path(), HashEmbedder);
    index.close();
    assert_eq!((index.embed_pending().unwrap(), index.status().embedded), (0, 0));
}

#[test]
fn regression_a_call_beside_a_running_one_leaves_its_phase_and_complaint_alone() {
    // regression: it said that all was well, or that the index was ready, before that was known.
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "a.ts", "alpha");
    let index = open(dir.path(), HashEmbedder);
    index.embed_error.say(Some("no model".into()));
    let mut runs = 0;
    index
        .embedding
        .run(|| {
            runs += 1;
            index.embed_or_report();
            assert!(index.embed_error.stands());
            assert_eq!((index.status().embedded, index.status().phase), (0, crate::index::Phase::Embedding));
            // The call above asked for another run: that one is the real one.
            if runs == 2 { bail!("stop") } else { Ok(0) }
        })
        .unwrap_err();
    index.embed_or_report();
    assert!(!index.embed_error.stands());
    assert_eq!((index.status().embedded, index.status().phase), (1, crate::index::Phase::Ready));
}

#[test]
fn regression_the_space_waits_while_another_process_writes() {
    // regression: an old release gave its scan up when a vacuum kept it from writing.
    let dir = tempfile::tempdir().unwrap();
    old_file(dir.path());
    let index = three_sets(dir.path(), 100);
    let start = now();
    let other = sql(dir.path());
    let round = |day: i64| index.clean_up_at(start + day * DAY).unwrap().vacuumed;
    for day in 0..=20 {
        other.execute("UPDATE meta SET value = ?1 WHERE key = 'last_indexed_at'", [day]).unwrap();
        assert!(!round(day), "day {day}");
    }
    assert!(round(21), "a round without a write of another");
    assert!(!round(22) && !round(23), "there is nothing left to give back");
    assert_eq!(left(dir.path()), [100, 0, 0]);
    // A process that had the file open all the time goes on in the file's new mode.
    other.execute("INSERT INTO meta VALUES('later', hex(zeroblob(50000)))", []).unwrap();
    other.execute("DELETE FROM meta WHERE key = 'later'", []).unwrap();
    assert_eq!((pragma(dir.path(), "auto_vacuum"), pragma(dir.path(), "integrity_check")), ("2".into(), "ok".into()));
}

#[test]
fn regression_a_large_old_file_is_never_locked_to_shrink_it() {
    // regression: the vacuum of a 760 MB file kept every other process from writing for 4.8 s.
    let dir = tempfile::tempdir().unwrap();
    old_file(dir.path());
    let index = three_sets(dir.path(), 1);
    let bytes = crate::index::clean_up::WHOLE_VACUUM_BYTES;
    sql(dir.path())
        .execute_batch(&format!("CREATE TABLE ballast(b); INSERT INTO ballast VALUES(zeroblob({bytes})); DROP TABLE ballast;"))
        .unwrap();
    let start = now();
    for day in 0..=3 {
        assert!(!index.clean_up_at(start + day * DAY).unwrap().vacuumed, "day {day}");
    }
    assert!(pragma(dir.path(), "freelist_count").parse::<u64>().unwrap() * 4096 >= bytes, "kept for later vectors");
}

#[test]
fn a_new_file_gives_its_space_back_while_another_process_writes() {
    let dir = tempfile::tempdir().unwrap();
    let index = three_sets(dir.path(), 400);
    let start = now();
    let other = sql(dir.path());
    for day in 0..=20 {
        other.execute("UPDATE meta SET value = ?1 WHERE key = 'last_indexed_at'", [day]).unwrap();
        assert_eq!(index.clean_up_at(start + day * DAY).unwrap().vacuumed, day == 15, "day {day}");
    }
    assert_eq!(left(dir.path()), [400, 0, 0]);
    let read = ["auto_vacuum", "freelist_count", "integrity_check"].map(|name| pragma(dir.path(), name));
    assert_eq!(read, ["2", "0", "ok"]);
}

#[test]
fn regression_a_clean_up_gives_the_space_back() {
    // regression: the pages stayed in the file, which never shrank.
    let dir = tempfile::tempdir().unwrap();
    let index = three_sets(dir.path(), 300);
    let size = || fs::metadata(dir.path().join("i.db")).unwrap().len();
    let start = now();
    assert!(!index.clean_up_at(start).unwrap().vacuumed);
    sql(dir.path()).query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(())).unwrap();
    let before = size();
    let done: Vec<_> = (1..=17).map(|day| index.clean_up_at(start + day * DAY).unwrap()).collect();
    assert_eq!(done.iter().map(|d| d.deleted).sum::<usize>(), 300);
    assert_eq!(done.iter().filter(|d| d.vacuumed).count(), 1);
    assert!(size() * 4 < before, "{before} bytes became {}", size());
    assert_eq!(left(dir.path()), [300, 0, 0]);
    assert!(!index.search("name7", 5, None).unwrap().is_empty());
}
