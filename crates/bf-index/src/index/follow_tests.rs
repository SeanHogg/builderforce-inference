//! Services that follow the same tree through one file.

use std::sync::Arc;

use super::*;
use crate::embed::stub::HashEmbedder;
use crate::index::vectors::tests::{open, sql, write, DAY, MINE};

#[test]
fn regression_taking_over_a_change_writes_nothing() {
    // regression: whoever saw a write of the other one wrote its own time down, which the
    // other one saw in turn: every event made both read all vectors again.
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "a.ts", "alpha");
    let services = [open(dir.path(), HashEmbedder), open(dir.path(), HashEmbedder)];
    let file = [dir.path().join("a.ts")];
    services.iter().for_each(|s| s.follow(&file));

    // Another process has indexed, long ago: a time written down now is another one.
    sql(dir.path()).execute("UPDATE meta SET value = '5' WHERE key = 'last_indexed_at'", []).unwrap();
    let watching = sql(dir.path());
    let writes = || watching.query_row("PRAGMA data_version", [], |r| r.get::<_, i64>(0)).unwrap();
    let before = writes();
    for service in &services {
        service.follow(&file);
        assert_eq!((writes(), service.status().last_indexed_at), (before, Some(5)));
    }
}

#[test]
fn two_services_that_follow_a_tree_keep_their_vectors_in_memory() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "a.ts", "alpha");
    let services = [open(dir.path(), HashEmbedder), open(dir.path(), HashEmbedder)];
    let file = [dir.path().join("a.ts")];
    let events = |n: usize| (0..n).for_each(|_| services.iter().for_each(|s| s.follow(&file)));
    let held = || {
        services.each_ref().map(|s| {
            s.search("alpha", 5, None).unwrap();
            s.vectors.read().unwrap().clone().unwrap()
        })
    };
    events(2);
    let before = held();
    events(20);
    for (service, before) in services.iter().zip(&before) {
        assert!(service.vectors.read().unwrap().as_ref().is_some_and(|now| Arc::ptr_eq(now, before)));
    }

    // A change still reaches both, and then there is quiet again.
    write(dir.path(), "a.ts", "beta");
    events(3);
    let before = held();
    assert!(before.iter().all(|vectors| vectors.len() == 1));
    assert!(services.iter().all(|s| s.search("beta", 5, None).unwrap()[0].symbol.as_deref() == Some("beta")));
    events(5);
    for (service, before) in services.iter().zip(&before) {
        assert!(service.vectors.read().unwrap().as_ref().is_some_and(|now| Arc::ptr_eq(now, before)));
    }
}

#[test]
fn regression_following_the_tree_says_that_the_vectors_are_in_use() {
    // regression: only the clean-ups said so, and a machine that sleeps may miss them while
    // another service counts the time.
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "a.ts", "alpha");
    let index = open(dir.path(), HashEmbedder);
    index.embed_pending().unwrap();
    let other = sql(dir.path());
    other
        .execute("INSERT INTO meta VALUES('vectors_observed_secs', ?1) ON CONFLICT(key) DO UPDATE SET value = excluded.value", [
            (13 * DAY).to_string(),
        ])
        .unwrap();
    index.follow(&[]);
    let used = "SELECT used_at FROM recipes WHERE fingerprint = ?1";
    assert_eq!(other.query_row(used, [MINE], |r| r.get::<_, i64>(0)).unwrap(), 13 * DAY);
}

#[test]
fn an_event_without_a_change_does_not_look_for_missing_vectors() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "a.ts", "alpha");
    let index = open(dir.path(), HashEmbedder);
    index.follow(&[]);
    assert_eq!((index.status().embedded, index.status().phase), (1, Phase::Ready));
    {
        // Through its own connection, so that it is no change by another process.
        let mut store = index.store.lock().unwrap();
        let gone: Vec<_> = store.vectors(MINE).unwrap().iter().map(|v| (v.chunk, v.hash)).collect();
        store.delete_stale_vectors(MINE, &gone).unwrap();
    }
    index.follow(&[dir.path().join("a.ts")]);
    assert_eq!(index.status().embedded, 0, "nothing told it to look");
    write(dir.path(), "b.ts", "beta");
    index.follow(&[dir.path().join("b.ts")]);
    assert_eq!(index.status().embedded, 2);
}
