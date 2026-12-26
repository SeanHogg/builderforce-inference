//! One index file, used by several builds at once. The tests see the index as a client
//! does; an installed old release is played by the SQL it runs.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use bf_index::search::Fusion;
use bf_index::{Embedder, Index};
use rusqlite::Connection;

const WORDS: [&str; 4] = ["alpha", "beta", "gamma", "delta"];

/// One axis per word of [`WORDS`]; another `shift` is another recipe: vectors of the same
/// width that point elsewhere. The query "wanted" means the first word.
struct Axes {
    recipe: &'static str,
    shift: usize,
}

impl Embedder for Axes {
    fn fingerprint(&self) -> String {
        self.recipe.into()
    }
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let axis = |t: &String| WORDS.iter().position(|w| t.contains(w)).unwrap_or(0);
        let one = |axis: usize| -> Vec<f32> { (0..WORDS.len()).map(|i| if i == axis { 1.0 } else { 0.0 }).collect() };
        Ok(texts.iter().map(|t| one((axis(t) + self.shift) % WORDS.len())).collect())
    }
}

/// A model that is configured and whose file cannot be read.
struct Unreadable;

impl Embedder for Unreadable {
    fn fingerprint(&self) -> String {
        String::new()
    }
    fn embed(&self, _: &[String]) -> Result<Vec<Vec<f32>>> {
        bail!("cannot read the model file")
    }
}

/// [`Axes`] that counts the texts it embedded.
struct Counted(Axes, Arc<AtomicUsize>);

impl Embedder for Counted {
    fn fingerprint(&self) -> String {
        self.0.fingerprint()
    }
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.1.fetch_add(texts.len(), Ordering::SeqCst);
        self.0.embed(texts)
    }
}

const R1: Axes = Axes { recipe: "emb1|bfi|m|r1|4|last-token|l2", shift: 1 };
const R2: Axes = Axes { recipe: "emb1|bfi|m|r2|4|last-token|l2", shift: 2 };

struct Workspace {
    dir: tempfile::TempDir,
}

impl Workspace {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        for word in WORDS {
            let text = format!("export function {word}() {{\n  return '{word}';\n}}\n");
            fs::write(dir.path().join(format!("{word}.ts")), text).unwrap();
        }
        Self { dir }
    }
    fn root(&self) -> &Path {
        self.dir.path()
    }
    fn db(&self) -> PathBuf {
        self.root().join("index.db")
    }
    fn open(&self, embedder: impl Embedder + 'static) -> Index {
        let index = Index::open(self.root(), &self.db(), Some(Arc::new(embedder))).unwrap();
        index.scan().unwrap();
        index
    }
    fn sql(&self) -> Connection {
        Connection::open(self.db()).unwrap()
    }
}

/// Every chunk has a vector, and they are of the index's own recipe: the word that no file
/// has is found by meaning alone, in the one file whose vector has the query's direction.
fn assert_own_vectors(index: &Index, name: &str) {
    let status = index.status();
    assert_eq!((status.embedded, status.chunks), (WORDS.len(), WORDS.len()), "{name}");
    let hits = index.search("wanted", 5, None).unwrap();
    assert_eq!(hits.first().map(|h| h.path.as_str()), Some("alpha.ts"), "{name}");
}

#[test]
fn regression_two_builds_with_different_recipes_keep_their_own_vectors() {
    // regression: the second one to open the file cleared the first one's vectors, and the
    // first one then filled the gaps in the second one's set.
    for (old, new) in [(R1, R2), (R2, R1)] {
        let w = Workspace::new();
        let first = w.open(old);
        first.embed_pending().unwrap();
        let second = w.open(new);
        assert_own_vectors(&first, "after the other opened the file");
        assert_eq!(second.status().embedded, 0);
        assert_eq!(first.embed_pending().unwrap(), 0, "nothing of its own was missing");
        second.embed_pending().unwrap();
        assert_own_vectors(&first, "first");
        assert_own_vectors(&second, "second");
        drop((first, second));
        assert_own_vectors(&w.open(R1), "r1, opened again");
        assert_own_vectors(&w.open(R2), "r2, opened again");
    }
}

/// [`Axes`] as wide as another model's.
struct Wider(Axes);

impl Embedder for Wider {
    fn fingerprint(&self) -> String {
        self.0.fingerprint()
    }
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(self.0.embed(texts)?.into_iter().map(|v| [v, vec![0.0; 3]].concat()).collect())
    }
    fn fusion(&self) -> Fusion {
        Fusion { min_share: 0.75, ..Fusion::EQUAL }
    }
}

#[test]
fn regression_a_few_vectors_do_not_push_the_keyword_hits_down() {
    // regression: while an index was being embedded, the nearest among the few chunks that
    // had a vector came first: MRR@10 0.17 with a tenth of them, 0.38 by keywords alone.
    let w = Workspace::new();
    let recipe = Axes { recipe: "emb1|bfi|m|r3|7|last-token|l2", shift: 0 };
    let index = w.open(Wider(recipe));
    index.embed_pending().unwrap();
    drop(index);
    let left = |n: usize| {
        w.sql().execute("DELETE FROM vectors WHERE chunk NOT IN (SELECT id FROM chunks ORDER BY path LIMIT ?1)", [n]).unwrap();
        let recipe = Axes { recipe: "emb1|bfi|m|r3|7|last-token|l2", shift: 0 };
        let index = Index::open(w.root(), &w.db(), Some(Arc::new(Wider(recipe)))).unwrap();
        assert_eq!(index.status().embedded, n);
        index.search("wanted", 5, None).unwrap().len()
    };
    assert_eq!(left(3), 3, "three of four: found by meaning alone");
    assert_eq!(left(2), 0, "two of four: no keyword matches, and the vectors do not count yet");
}

#[test]
fn an_index_that_moves_to_another_model_is_searchable_throughout_and_embedded_once() {
    let w = Workspace::new();
    w.open(R2).embed_pending().unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let other = || Axes { recipe: "emb1|bfi|another-model|r3|7|last-token|l2", shift: 1 };
    let index = w.open(Wider(other()));
    assert_eq!(index.status().embedded, 0);
    for word in WORDS {
        assert_eq!(index.search(word, 5, None).unwrap()[0].path, format!("{word}.ts"), "by keywords, before the first vector");
    }
    assert_eq!(index.embed_pending().unwrap(), WORDS.len());
    assert_own_vectors(&index, "after the move");
    drop(index);

    // The next start has nothing left to do, and an app that still has the old model keeps its set.
    assert_eq!(w.open(Counted(other(), calls.clone())).embed_pending().unwrap(), 0);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let old = w.open(R2);
    assert_own_vectors(&old, "the old model");
    assert_eq!(old.embed_pending().unwrap(), 0);
}

#[test]
fn regression_equal_text_under_a_new_recipe_is_embedded_by_the_new_recipe() {
    // regression: a cache in builderforce-memory was keyed by the text's hash without the
    // recipe, and refilled an r2 store with r1 vectors. A row's hash is no such key.
    let w = Workspace::new();
    w.open(R1).embed_pending().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    assert_eq!(w.open(Counted(R2, calls.clone())).embed_pending().unwrap(), WORDS.len());
    assert_eq!(calls.load(Ordering::SeqCst), WORDS.len(), "each text went through the r2 embedder");

    let conn = w.sql();
    for embedder in [R1, R2] {
        let mut stmt = conn
            .prepare(
                "SELECT c.path, v.embedding FROM vectors v JOIN chunks c ON c.id = v.chunk
                 JOIN recipes r ON r.id = v.recipe WHERE r.fingerprint = ?1",
            )
            .unwrap();
        let rows = stmt.query_map([embedder.recipe], |r| Ok((r.get(0)?, r.get(1)?))).unwrap();
        let rows: Vec<(String, Vec<u8>)> = rows.collect::<Result<_, _>>().unwrap();
        assert_eq!(rows.len(), WORDS.len());
        for (path, stored) in rows {
            assert_eq!(stored, blob(&embedder, &path), "{path} under {}", embedder.recipe);
        }
    }
}

/// `embedder`'s vector for `text`, as it is stored.
fn blob(embedder: &Axes, text: &str) -> Vec<u8> {
    embedder.embed(&[text.to_string()]).unwrap()[0].iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// What releases up to 2026.12.23 do to give each chunk without a vector one of theirs.
fn old_release_embeds(conn: &Connection) {
    let mut stmt = conn.prepare("SELECT id, path FROM chunks WHERE embedding IS NULL").unwrap();
    let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?))).unwrap();
    let rows: Vec<(i64, String)> = rows.collect::<Result<_, _>>().unwrap();
    for (id, path) in rows {
        conn.execute("UPDATE chunks SET embedding=?2 WHERE id=?1", rusqlite::params![id, blob(&R1, &path)]).unwrap();
    }
}

#[test]
fn regression_an_installed_old_release_cannot_mix_its_vectors_in() {
    // regression: an old process, still open when a new build took the file over, wrote its
    // vectors into the rows the new one had emptied, under the new one's fingerprint.
    let w = Workspace::new();
    Index::open(w.root(), &w.db(), None).unwrap().scan().unwrap();
    let old = w.sql();
    old.execute("INSERT INTO meta(key, value) VALUES('embedder', ?1)", [R1.recipe]).unwrap();
    old_release_embeds(&old);

    let new = w.open(R2);
    assert_eq!(new.status().chunks, WORDS.len(), "the text index is taken over");
    assert_eq!(new.status().embedded, 0, "the old vectors are not");
    old_release_embeds(&old);
    new.embed_pending().unwrap();
    assert_own_vectors(&new, "beside the old release");
    let theirs = "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL";
    assert_eq!(old.query_row(theirs, [], |r| r.get::<_, usize>(0)).unwrap(), WORDS.len(), "the old release keeps its own");
}

#[test]
fn regression_an_unreadable_model_leaves_the_vectors_alone_and_gives_its_error() {
    // regression: its empty fingerprint read as another recipe, and opening cleared them all.
    let w = Workspace::new();
    w.open(R2).embed_pending().unwrap();
    let index = w.open(Unreadable);
    let error = index.embed_pending().unwrap_err();
    assert!(error.to_string().contains("cannot read the model file"), "{error}");
    assert_eq!(index.search("alpha", 5, None).unwrap()[0].path, "alpha.ts", "keywords still find it");
    drop(index);
    assert_own_vectors(&w.open(R2), "after the model is back");
}

#[test]
fn regression_a_vector_is_not_used_for_a_chunk_that_took_over_its_id() {
    // regression: a vector was known by its chunk's id alone, and SQLite gives the highest
    // id out again. The trigger is dropped to show that no search relies on it.
    let w = Workspace::new();
    let index = w.open(R2);
    index.embed_pending().unwrap();
    assert_own_vectors(&index, "at first");
    let conn = w.sql();
    conn.execute_batch("DROP TRIGGER IF EXISTS chunks_delete_vectors").unwrap();
    // As another process does when files change: what was alpha's row is another text now.
    conn.execute("UPDATE chunks SET path='zeta.ts', text='beta', symbol=NULL WHERE path='alpha.ts'", []).unwrap();

    let found = |index: &Index| index.search("wanted", 5, None).unwrap().iter().any(|h| h.path == "zeta.ts");
    assert!(!found(&index), "from the vectors in memory");
    drop(index);
    let again = Index::open(w.root(), &w.db(), Some(Arc::new(R2))).unwrap();
    assert!(!found(&again), "from the vectors in the file");
    assert_eq!(again.embed_pending().unwrap(), 1, "the changed chunk is embedded again");
    assert!(found(&again));
    let triggers = "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND name='chunks_delete_vectors'";
    assert_eq!(w.sql().query_row(triggers, [], |r| r.get::<_, usize>(0)).unwrap(), 1, "opening puts it back");
}

#[test]
fn a_changed_text_beside_its_old_hash_is_not_searched_by_the_old_vector() {
    // No release changes a text in place. If one did, with the triggers gone, the hash on
    // the chunk's row would be wrong: the search itself still sees that the text is another.
    let w = Workspace::new();
    w.open(R2).embed_pending().unwrap();
    let index = Index::open(w.root(), &w.db(), Some(Arc::new(R2))).unwrap();
    w.sql()
        .execute_batch(
            "DROP TRIGGER chunks_delete_vectors; DROP TRIGGER chunks_change_hash;
             UPDATE chunks SET path='zeta.ts', text='beta', symbol=NULL WHERE path='alpha.ts';",
        )
        .unwrap();
    assert!(index.search("wanted", 5, None).unwrap().iter().all(|h| h.path != "zeta.ts"));
}

#[test]
fn regression_an_old_release_that_drops_the_tables_leaves_no_vector_in_use() {
    // regression: a release with another schema number drops the chunks and their trigger,
    // and the new ones are numbered from 1 again.
    let w = Workspace::new();
    w.open(R2).embed_pending().unwrap();
    w.sql()
        .execute_batch(
            "DROP TABLE files; DROP TABLE chunks; DROP TABLE chunks_fts; DROP TABLE symbols;
             DROP TABLE file_idents; UPDATE meta SET value='1' WHERE key='schema';",
        )
        .unwrap();
    // The first file is another one now, so the ids belong to other texts.
    fs::write(w.root().join("a.ts"), "export function first() {\n  return 'delta';\n}\n").unwrap();
    let index = w.open(R2);
    index.embed_pending().unwrap();
    let status = index.status();
    assert_eq!((status.embedded, status.chunks), (WORDS.len() + 1, WORDS.len() + 1));
    assert_eq!(index.search("wanted", 5, None).unwrap()[0].path, "alpha.ts");
}
