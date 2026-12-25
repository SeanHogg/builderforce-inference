//! How long vectors that no build uses are kept.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use super::*;
use crate::embed::stub::HashEmbedder;
use crate::Index;

const MINE: &str = "test/hash-64";
const OTHER: &str = "other";
const NOW: i64 = 1_800_000_000;
const DAY: i64 = 24 * 3600;

/// One chunk with a vector under each recipe, last used at the given times.
fn used_at(times: [(&str, i64); 2]) -> Store {
    let mut store = Store::in_memory().unwrap();
    let insert = "INSERT INTO chunks(path, start_line, end_line, kind, text) VALUES('a', 1, 1, 'x', 'text')";
    store.conn.execute(insert, []).unwrap();
    for (recipe, at) in times {
        let chunk = store.unembedded(recipe, 1).unwrap().remove(0);
        store.set_embeddings(recipe, &[(chunk, vec![1.0])], at).unwrap();
    }
    store
}

fn kept(store: &Store) -> [usize; 2] {
    [MINE, OTHER].map(|r| store.embedded(r).unwrap())
}

#[test]
fn an_unused_recipe_keeps_its_vectors_for_the_whole_time_and_no_longer() {
    let store = used_at([(MINE, NOW), (OTHER, NOW - KEEP_UNUSED_SECS)]);
    assert!(store.clocks_agree(NOW).unwrap());
    assert_eq!(store.delete_unused_vectors(NOW, 10).unwrap(), 0);
    assert_eq!(kept(&store), [1, 1]);
    assert_eq!(store.delete_unused_vectors(NOW + 1, 10).unwrap(), 1);
    assert_eq!(kept(&store), [1, 0]);
}

#[test]
fn a_date_in_the_future_starts_to_count_again_from_now() {
    let store = used_at([(MINE, NOW), (OTHER, NOW + 1_000)]);
    assert!(!store.clocks_agree(NOW).unwrap(), "nothing may be deleted on this round");
    assert!(store.clocks_agree(NOW).unwrap(), "the date was put right");
    assert_eq!(store.delete_unused_vectors(NOW + KEEP_UNUSED_SECS, 10).unwrap(), 0);
    assert_eq!(store.delete_unused_vectors(NOW + KEEP_UNUSED_SECS + 1, 10).unwrap(), 2, "both, unless used");
}

#[test]
fn using_a_recipe_never_moves_its_date_back() {
    let store = used_at([(MINE, NOW), (OTHER, NOW - 9_000)]);
    store.use_recipe(MINE, NOW - 5_000).unwrap();
    assert!(!store.clocks_agree(NOW - 5_000).unwrap(), "the clock went back, and it shows");
}

#[test]
fn a_chunk_takes_its_vectors_with_it_and_a_changed_one_gets_none() {
    let mut store = used_at([(MINE, NOW), (OTHER, NOW)]);
    let read = store.unembedded("third", 10).unwrap().remove(0);
    store.conn.execute("UPDATE chunks SET text = 'changed while the model ran'", []).unwrap();
    assert_eq!(store.set_embeddings("third", &[(read, vec![1.0])], NOW).unwrap(), 0);
    assert_eq!(store.unembedded("third", 10).unwrap().len(), 1, "it is still to do");
    store.remove_file("a").unwrap();
    let left: i64 = store.conn.query_row("SELECT COUNT(*) FROM vectors", [], |r| r.get(0)).unwrap();
    assert_eq!(left, 0);
}

#[test]
fn a_row_an_old_release_wrote_is_hashed_when_read_and_then_for_good() {
    let mut store = used_at([(MINE, NOW), (OTHER, NOW)]);
    let hashes = |store: &Store| -> i64 {
        store.conn.query_row("SELECT COUNT(hash) FROM chunks", [], |r| r.get(0)).unwrap()
    };
    assert_eq!(hashes(&store), 0, "its INSERT does not know the column");
    assert_eq!(store.vectors(MINE).unwrap().len(), 1);
    let id = store.check_vectors(MINE, i64::MIN, 10).unwrap().unwrap();
    assert_eq!(store.check_vectors(MINE, id, 10).unwrap(), None);
    assert_eq!((hashes(&store), store.vectors(MINE).unwrap().len()), (1, 1));

    store.conn.execute("UPDATE chunks SET text = 'another'", []).unwrap();
    assert_eq!((hashes(&store), store.vectors(MINE).unwrap().len()), (0, 0), "a changed text has no hash");
    store.check_vectors(MINE, i64::MIN, 10).unwrap();
    assert_eq!(kept(&store), [0, 1], "each recipe checks its own");
}

/// An index of one file, with a vector of its own, one of another recipe last used at
/// `other_at`, and one in the column of the old releases.
fn index(dir: &Path, other_at: i64) -> Index {
    fs::write(dir.join("a.ts"), "export function alpha() {}\n").unwrap();
    let db = dir.join("i.db");
    let index = Index::open(dir, &db, Some(Arc::new(HashEmbedder))).unwrap();
    index.scan().unwrap();
    index.embed_pending().unwrap();
    let mut store = Store::open(&db).unwrap();
    let chunk = store.unembedded(OTHER, 1).unwrap().remove(0);
    store.set_embeddings(OTHER, &[(chunk, vec![1.0])], other_at).unwrap();
    store.conn.execute("UPDATE chunks SET embedding = zeroblob(4)", []).unwrap();
    index
}

/// The recipes' vectors that are left, and whether the old releases' column has any.
fn left(dir: &Path) -> ([usize; 2], bool) {
    let store = Store::open(&dir.join("i.db")).unwrap();
    let legacy = "SELECT EXISTS(SELECT 1 FROM chunks WHERE embedding IS NOT NULL)";
    (kept(&store), store.conn.query_row(legacy, [], |r| r.get(0)).unwrap())
}

#[test]
fn a_service_that_stays_open_keeps_its_vectors_and_clears_the_unused_ones() {
    let dir = tempfile::tempdir().unwrap();
    let start = crate::index::now();
    let index = index(dir.path(), start);
    // An hour on: later than the date that opening the file has just recorded.
    let start = start + 3600;
    for day in 0..=30 {
        index.clean_up_at(start + day * DAY).unwrap();
        assert_eq!(left(dir.path()), ([1, usize::from(day < 14)], day <= 14), "day {day}");
    }
}

#[test]
fn a_clock_that_went_back_deletes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let start = crate::index::now();
    let index = index(dir.path(), start - 2 * KEEP_UNUSED_SECS);
    // Its own date, from opening the file, lies after this one.
    assert_eq!(index.clean_up_at(start - KEEP_UNUSED_SECS / 2).unwrap(), 0);
    assert_eq!(left(dir.path()), ([1, 1], true));
}
