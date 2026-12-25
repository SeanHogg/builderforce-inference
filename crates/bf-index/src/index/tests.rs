//! Scan, search, repo map and reference checks of one workspace.

use super::*;
use crate::embed::stub::HashEmbedder;
use std::fs;

fn workspace() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        src.join("membership.ts"),
        "export function resolveMembership(userId: string) {\n  return tenantRoles(userId);\n}\n",
    )
    .unwrap();
    fs::write(
        src.join("limits.ts"),
        "export class PlanLimits {\n  check(seats: number) {\n    return seats < 5;\n  }\n}\n",
    )
    .unwrap();
    fs::write(src.join("use.ts"), "import { PlanLimits } from './limits';\nnew PlanLimits().check(3);\n").unwrap();
    fs::create_dir_all(dir.path().join("node_modules/x")).unwrap();
    fs::write(dir.path().join("node_modules/x/index.js"), "function resolveMembership() {}\n").unwrap();
    dir
}

fn index(dir: &Path, embed: bool) -> Index {
    let emb: Option<Arc<dyn Embedder>> = if embed { Some(Arc::new(HashEmbedder)) } else { None };
    let idx = Index::with_store(dir, Path::new(""), Store::in_memory().unwrap(), emb).unwrap();
    idx.scan().unwrap();
    idx.embed_pending().unwrap();
    idx
}

#[test]
fn a_closed_index_ends_its_scan_and_forgets_no_file() {
    let dir = tempfile::tempdir().unwrap();
    let write = |file: &str| std::fs::write(dir.path().join(file), "export function alpha() {}\n").unwrap();
    let open = || Index::open(dir.path(), &dir.path().join("i.db"), None).unwrap();
    write("a.ts");
    write("b.ts");
    open().scan().unwrap();
    write("c.ts");
    let index = open();
    index.close();
    index.scan().unwrap();
    assert_eq!(index.status().files, 2);
}

#[test]
fn keyword_search_finds_split_identifier_and_skips_node_modules() {
    let dir = workspace();
    let idx = index(dir.path(), false);
    let hits = idx.search("where is membership resolved", 5, None).unwrap();
    assert_eq!(hits[0].path, "src/membership.ts");
    assert_eq!(hits[0].symbol.as_deref(), Some("resolveMembership"));
    assert!(hits.iter().all(|h| !h.path.contains("node_modules")));
    assert_eq!(idx.status().phase, Phase::Ready);
}

#[test]
fn vectors_join_ranking_and_prefix_filters() {
    let dir = workspace();
    let idx = index(dir.path(), true);
    let st = idx.status();
    assert_eq!(st.embedded, st.chunks);
    let hits = idx.search("PlanLimits seats", 5, Some("src/limits")).unwrap();
    assert!(!hits.is_empty());
    assert!(hits.iter().all(|h| h.path == "src/limits.ts"));
    assert!(hits.iter().any(|h| h.source == Source::Hybrid));
}

/// An on-disk index with every chunk embedded as releases up to 2026.12.23 did it: a
/// vector on the chunk's row, and `recorded` as the fingerprint of them all.
fn stored_index(dir: &Path, db: &Path, recorded: &str) {
    let idx = Index::open(dir, db, None).unwrap();
    idx.scan().unwrap();
    drop(idx);
    Store::open(db).unwrap().set_meta("embedder", recorded).unwrap();
    let conn = rusqlite::Connection::open(db).unwrap();
    assert!(conn.execute("UPDATE chunks SET embedding = zeroblob(256)", []).unwrap() > 0);
}

#[test]
fn regression_a_store_with_a_legacy_fingerprint_loads_and_is_re_embedded() {
    let dir = workspace();
    let db = dir.path().join("legacy.db");
    // What this index wrote before the one fingerprint policy.
    stored_index(dir.path(), &db, "fastembed/bge-small-en-v1.5");

    let idx = Index::open(dir.path(), &db, Some(Arc::new(HashEmbedder))).unwrap();
    assert!(idx.status().chunks > 0, "the chunks load");
    assert_eq!(idx.status().embedded, 0, "the legacy vectors are dropped, never compared");
    idx.embed_pending().unwrap();
    assert_eq!(idx.status().embedded, idx.status().chunks);
}

#[test]
fn regression_a_store_with_no_fingerprint_loads_and_is_re_embedded() {
    let dir = workspace();
    let db = dir.path().join("none.db");
    // Built with no embedder at all: no fingerprint was ever recorded.
    let bare = Index::open(dir.path(), &db, None).unwrap();
    bare.scan().unwrap();
    assert_eq!(bare.store.lock().unwrap().meta("embedder").unwrap(), None);
    drop(bare);

    let idx = Index::open(dir.path(), &db, Some(Arc::new(HashEmbedder))).unwrap();
    assert!(idx.status().chunks > 0);
    assert_eq!(idx.status().embedded, 0);
    idx.embed_pending().unwrap();
    assert_eq!(idx.status().embedded, idx.status().chunks);
}

#[test]
fn the_same_fingerprint_keeps_its_vectors() {
    let dir = workspace();
    let db = dir.path().join("same.db");
    let first = Index::open(dir.path(), &db, Some(Arc::new(HashEmbedder))).unwrap();
    first.scan().unwrap();
    first.embed_pending().unwrap();
    drop(first);
    let idx = Index::open(dir.path(), &db, Some(Arc::new(HashEmbedder))).unwrap();
    assert_eq!(idx.status().embedded, idx.status().chunks);
}

#[test]
fn repo_map_ranks_referenced_file_and_caches() {
    let dir = workspace();
    let idx = index(dir.path(), false);
    let map = idx.repo_map(500, &[]).unwrap();
    assert!(map.find("src/limits.ts").unwrap() < map.find("src/membership.ts").unwrap());
    assert_eq!(idx.repo_map(500, &[]).unwrap(), map);
}

#[test]
fn repo_map_resolves_same_named_definitions_through_imports() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("app")).unwrap();
    fs::create_dir_all(root.join("core")).unwrap();
    fs::write(root.join("app/config.ts"), "export class Config {
  legacy = true;
}
").unwrap();
    fs::write(root.join("core/config.ts"), "export class Config {
  port = 1;
}
").unwrap();
    for i in 0..3 {
        fs::write(
            root.join(format!("core/user{i}.ts")),
            format!("import {{ Config }} from './config';
export function start{i}() {{
  return new Config();
}}
"),
        )
        .unwrap();
    }
    let idx = index(root, false);
    let map = idx.repo_map(2000, &[]).unwrap();
    assert!(map.find("core/config.ts").unwrap() < map.find("app/config.ts").unwrap(), "{map}");

    // A task naming a file pulls it up, and the query is part of the cache key.
    let q = idx
        .repo_map_with(&RepoMapOptions { max_tokens: 2000, focus: &[], query: Some("why does user2 fail") })
        .unwrap();
    assert!(q.find("core/user2.ts").unwrap() < q.find("core/user0.ts").unwrap(), "{q}");
    assert_ne!(q, map);
}

#[test]
fn reindex_detects_deleted_symbol_for_reference_check() {
    let dir = workspace();
    let idx = index(dir.path(), false);
    let memory = vec!["Always call `resolveMembership()` in src/membership.ts before `PlanLimits`.".to_string()];
    let before = idx.check_references(&memory).unwrap();
    assert!(before[0].missing.is_empty(), "{:?}", before[0].missing);
    assert_eq!(before[0].checked, 3);

    let f = dir.path().join("src/membership.ts");
    fs::remove_file(&f).unwrap();
    assert_eq!(idx.reindex_paths(&[f]).unwrap(), 1);
    let after = idx.check_references(&memory).unwrap();
    let missing: Vec<_> = after[0].missing.iter().map(|m| m.reference.as_str()).collect();
    assert!(missing.contains(&"resolveMembership"));
    assert!(missing.contains(&"src/membership.ts"));
    assert!(!missing.contains(&"PlanLimits"));
}
