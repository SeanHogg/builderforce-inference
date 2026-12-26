//! One recipe's vectors beside another's, and beside chunks that change.

use super::*;

const MINE: &str = "test/hash-64";
const OTHER: &str = "other";

/// One chunk, written as an old release does, with a vector under each recipe.
pub(in crate::store) fn one_chunk(recipes: [&str; 2]) -> Store {
    let mut store = Store::in_memory().unwrap();
    let insert = "INSERT INTO chunks(path, start_line, end_line, kind, text) VALUES('a', 1, 1, 'x', 'text')";
    store.conn.execute(insert, []).unwrap();
    assert_eq!(hashes(&store), 0, "an old release's INSERT does not know the column");
    for recipe in recipes {
        store.use_recipe(recipe).unwrap();
        let chunk = store.unembedded(recipe, 0, 1).unwrap().remove(0);
        store.set_embeddings(recipe, &[(chunk, vec![1.0])]).unwrap();
    }
    store
}

fn hashes(store: &Store) -> i64 {
    store.conn.query_row("SELECT COUNT(hash) FROM chunks", [], |r| r.get(0)).unwrap()
}

#[test]
fn a_chunk_takes_its_vectors_with_it_and_a_changed_one_gets_none() {
    let mut store = one_chunk([MINE, OTHER]);
    store.use_recipe("third").unwrap();
    let read = store.unembedded("third", 0, 10).unwrap().remove(0);
    store.conn.execute("UPDATE chunks SET text = 'changed while the model ran'", []).unwrap();
    assert_eq!(store.set_embeddings("third", &[(read, vec![1.0])]).unwrap(), 0);
    assert_eq!(store.unembedded("third", 0, 10).unwrap().len(), 1, "it is still to do");
    store.remove_file("a").unwrap();
    let left: i64 = store.conn.query_row("SELECT COUNT(*) FROM vectors", [], |r| r.get(0)).unwrap();
    assert_eq!(left, 0);
}

#[test]
fn the_text_hash_is_kept_with_the_vector_and_goes_with_the_text() {
    let mut store = one_chunk([MINE, OTHER]);
    assert_eq!(hashes(&store), 1);
    store.conn.execute("UPDATE chunks SET hash = NULL", []).unwrap();
    assert_eq!(store.vectors(MINE).unwrap().len(), 1, "a row without one is hashed when it is read");

    store.conn.execute("UPDATE chunks SET text = 'another'", []).unwrap();
    assert_eq!((hashes(&store), store.vectors(MINE).unwrap().len()), (0, 0));
    let (last, stale) = store.stale_vectors(MINE, 0, 10).unwrap();
    assert_eq!((last, stale.len()), (Some(1), 1));
    store.delete_stale_vectors(MINE, &stale).unwrap();
    assert_eq!([MINE, OTHER].map(|r| store.embedded(r).unwrap()), [0, 1], "each recipe checks its own");
}

#[test]
fn a_vector_that_was_replaced_since_it_was_found_stale_is_kept() {
    let mut store = one_chunk([MINE, OTHER]);
    store.conn.execute("UPDATE chunks SET text = 'another'", []).unwrap();
    let (_, stale) = store.stale_vectors(MINE, 0, 10).unwrap();
    let chunk = store.chunks_by_ids(&[1]).unwrap().remove(0);
    store.set_embeddings(MINE, &[(chunk, vec![2.0])]).unwrap();
    store.delete_stale_vectors(MINE, &stale).unwrap();
    assert_eq!(store.vectors(MINE).unwrap().len(), 1);
}
