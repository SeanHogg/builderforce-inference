use std::fs;
use std::path::Path;

use serde_json::json;

use super::super::{scan_store, Unresolved};
use crate::manifest::MANIFEST_FILE;

const FIRST: &str = "big-00001-of-00003.gguf";
const SECOND: &str = "big-00002-of-00003.gguf";
const THIRD: &str = "big-00003-of-00003.gguf";

fn write(path: &Path, bytes: &[u8]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

#[test]
fn regression_a_model_in_parts_is_one_model_of_all_their_bytes() {
    // regression: each part was listed as a model of its own, at its own size.
    let store = tempfile::tempdir().unwrap();
    let folder = store.path().join("org--big");
    for (part, len) in [(THIRD, 5), (FIRST, 1), (SECOND, 30)] {
        write(&folder.join(part), &vec![0; len]);
    }
    write(&folder.join("other.gguf"), b"GGUF");
    let scan = scan_store(store.path()).unwrap();
    assert!(scan.refused.is_empty(), "{:?}", scan.refused);
    let listed: Vec<_> = scan.models.iter().map(|m| (m.name.as_str(), m.path.clone(), m.size)).collect();
    assert_eq!(listed, [("big", folder.join(FIRST), 36), ("other", folder.join("other.gguf"), 4)]);
    assert!(scan.incomplete().is_empty());

    // By the listed name, and by the first file's.
    assert_eq!(scan.resolve_in_store(store.path(), "big").unwrap().path, folder.join(FIRST));
    let by_file = scan.resolve_in_store(store.path(), &format!("org--big/{FIRST}")).unwrap();
    assert_eq!(by_file.path, bf_home::canonicalize(&folder.join(FIRST)).unwrap());
}

#[test]
fn a_model_with_a_part_missing_is_refused_by_that_parts_name() {
    for missing in [FIRST, SECOND, THIRD] {
        let store = tempfile::tempdir().unwrap();
        let there: Vec<_> = [FIRST, SECOND, THIRD].into_iter().filter(|part| *part != missing).collect();
        for part in &there {
            write(&store.path().join(part), b"GGUF");
        }
        let scan = scan_store(store.path()).unwrap();
        assert!(scan.models.is_empty(), "{:?}", scan.models);
        let [refusal] = scan.refused.as_slice() else { panic!("{:?}", scan.refused) };
        assert_eq!((refusal.model.as_deref(), &refusal.path), (Some("big"), &store.path().join(there[0])));
        assert!(refusal.reason.starts_with(&format!("{missing} is missing")), "{}", refusal.reason);
        assert!(refusal.reason.ends_with(&format!("bfi rm \"{}\"", refusal.path.display())), "{}", refusal.reason);
        let left: Vec<_> = there.iter().map(|part| store.path().join(part)).collect();
        assert_eq!(scan.incomplete(), [("big".to_string(), left)]);
        for name in ["big", FIRST] {
            assert!(matches!(scan.resolve_in_store(store.path(), name), Err(Unresolved::NotFound(_))), "{name} without {missing}");
        }
    }
}

/// A tenant GGUF artifact that lists `parts`, each of four bytes.
fn artifact(store: &Path, parts: &[&str]) -> std::path::PathBuf {
    let files: Vec<_> = parts.iter().map(|part| json!({ "path": part, "sha256": "a".repeat(64), "bytes": 4 })).collect();
    let manifest = json!({
        "id": "art_big", "tenantId": 42, "format": "gguf", "architecture": "qwen3",
        "files": files, "license": "apache-2.0", "provenance": {}
    });
    let dir = store.join("tenant").join("art_big");
    write(&dir.join(MANIFEST_FILE), manifest.to_string().as_bytes());
    for part in parts {
        write(&dir.join(part), b"GGUF");
    }
    dir
}

#[test]
fn a_tenant_model_in_parts_needs_each_of_them_as_listed() {
    let store = tempfile::tempdir().unwrap();
    // The manifest may list them in any order: the first is still what is opened.
    let dir = artifact(store.path(), &[THIRD, FIRST, SECOND]);
    let scan = scan_store(store.path()).unwrap();
    assert!(scan.refused.is_empty(), "{:?}", scan.refused);
    let [model] = scan.models.as_slice() else { panic!("{:?}", scan.models) };
    assert_eq!((model.name.as_str(), model.size), ("tenant/art_big", 12));
    assert_eq!(model.path, bf_home::canonicalize(&dir.join(FIRST)).unwrap());

    let refusal = || {
        let scan = scan_store(store.path()).unwrap();
        assert!(scan.models.is_empty(), "{:?}", scan.models);
        scan.refused[0].reason.clone()
    };
    write(&dir.join(THIRD), b"another size");
    assert!(refusal().starts_with(&format!("{THIRD}: 12 bytes on disk")), "{}", refusal());
    fs::remove_file(dir.join(THIRD)).unwrap();
    assert!(refusal().starts_with(&format!("{THIRD}: not on disk")), "{}", refusal());
    artifact(store.path(), &[FIRST, SECOND]);
    assert!(refusal().starts_with(&format!("{THIRD}: not listed")), "{}", refusal());
}

/// What `ollama` and the Hugging Face cache leave: links whose targets are named by digest.
#[cfg(unix)]
#[test]
fn links_to_parts_of_other_names_are_opened_as_the_links() {
    let root = tempfile::tempdir().unwrap();
    let store = root.path().join("store");
    fs::create_dir_all(&store).unwrap();
    for (part, blob) in [(FIRST, "aaa"), (SECOND, "bbb"), (THIRD, "ccc")] {
        write(&root.path().join(blob), b"GGUF");
        std::os::unix::fs::symlink(root.path().join(blob), store.join(part)).unwrap();
    }
    let scan = scan_store(&store).unwrap();
    assert_eq!(scan.models[0].size, 12);
    let found = scan.resolve_in_store(&store, FIRST).unwrap();
    assert_eq!(found.path, bf_home::canonicalize(&store).unwrap().join(FIRST), "the others are beside the link");
}
