use super::*;

#[test]
fn import_empty_ollama_dir() {
    let ollama = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let n = import_ollama(ollama.path(), store.path()).unwrap().linked;
    assert_eq!(n, 0);
}

/// An Ollama dir holding one model (`llama3.2:latest`, blob `GGUF-FAKE`); returns its
/// manifests folder for the model.
fn fake_ollama(ollama: &Path) -> PathBuf {
    let man_dir = ollama.join("manifests").join("registry.ollama.ai").join("library").join("llama3.2");
    fs::create_dir_all(&man_dir).unwrap();
    let blobs = ollama.join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    fs::write(blobs.join("sha256-abc123def"), b"GGUF-FAKE").unwrap();
    let manifest = serde_json::json!({
        "schemaVersion": 2,
        "layers": [
            { "mediaType": "application/vnd.ollama.image.params", "digest": "sha256:skip" },
            { "mediaType": "application/vnd.ollama.image.model", "digest": "sha256:abc123def" }
        ]
    });
    fs::write(man_dir.join("latest"), serde_json::to_vec(&manifest).unwrap()).unwrap();
    man_dir
}

#[test]
fn import_links_model_layer() {
    let ollama = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    fake_ollama(ollama.path());

    let n = import_ollama(ollama.path(), store.path()).unwrap().linked;
    assert_eq!(n, 1);
    let dest = store.path().join("ollama").join("llama3.2-latest.gguf");
    assert!(dest.exists());
    assert_eq!(fs::read(&dest).unwrap(), b"GGUF-FAKE");

    let n2 = import_ollama(ollama.path(), store.path()).unwrap().linked;
    assert_eq!(n2, 1);
}

#[test]
fn regression_a_failed_manifest_is_reported_and_counted_never_dropped() {
    // regression: `if let Ok(..)` dropped a manifest that failed to import, silently.
    let ollama = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let man_dir = fake_ollama(ollama.path());
    fs::write(man_dir.join("broken"), b"{ not json").unwrap();
    let imported = import_ollama(ollama.path(), store.path()).unwrap();
    assert_eq!(imported, Imported { linked: 1, failed: 1 });
    let line = imported.summary(ollama.path());
    assert!(line.starts_with("imported 1 model(s) from ") && line.ends_with(", 1 failed (see above)"), "{line}");
    assert!(!Imported { linked: 2, failed: 0 }.summary(ollama.path()).contains("failed"));
}

/// The hard link failing as across devices, so the symlink fallback runs.
fn cross_device(_: &Path, _: &Path) -> std::io::Result<()> {
    Err(std::io::Error::other("simulated EXDEV: the blob store is on another device"))
}

#[cfg(unix)]
#[test]
fn regression_an_import_that_fell_back_to_a_symlink_is_listed_and_resolves() {
    // regression: the store walk skipped every symlink, so an import across devices (the
    // hard link fails, the symlink fallback runs) vanished from `bfi ls` and serving.
    let ollama = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    fake_ollama(ollama.path());
    assert_eq!(import_with(ollama.path(), store.path(), cross_device).unwrap().linked, 1);
    let dest = store.path().join("ollama").join("llama3.2-latest.gguf");
    assert!(fs::symlink_metadata(&dest).unwrap().file_type().is_symlink(), "the fallback ran");

    let scan = bfi_runtime::scan_store(store.path()).unwrap();
    let listed: Vec<(&str, u64)> = scan.models.iter().map(|m| (m.name.as_str(), m.size)).collect();
    assert_eq!(listed, vec![("llama3.2-latest", 9)], "{:?}", scan.refused);
    assert_eq!(scan.resolve_in_store(store.path(), "llama3.2-latest").map(|r| r.path), Ok(dest.clone()), "by its listed name");
    // By its path it resolves to the canonical target that was checked (L3).
    let target = fs::canonicalize(&dest).unwrap();
    assert_eq!(scan.resolve_in_store(store.path(), "ollama/llama3.2-latest.gguf").map(|r| r.path), Ok(target));
}

#[cfg(unix)]
#[test]
fn regression_a_relative_ollama_dir_gives_a_symlink_that_resolves() {
    // regression: the symlink fallback named the blob by the relative path it was given,
    // which resolves against the link's own folder (the store), so the link dangled.
    // The Ollama dir sits under the test's working directory and is named relative to it.
    let ollama = tempfile::tempdir_in(".").unwrap();
    let relative = PathBuf::from(ollama.path().file_name().unwrap());
    assert!(relative.is_relative() && relative.is_dir());
    let store = tempfile::tempdir().unwrap();
    fake_ollama(&relative);
    assert_eq!(import_with(&relative, store.path(), cross_device).unwrap(), Imported { linked: 1, failed: 0 });
    let dest = store.path().join("ollama").join("llama3.2-latest.gguf");
    assert!(fs::read_link(&dest).unwrap().is_absolute(), "the link names the blob absolutely");
    assert_eq!(fs::read(&dest).unwrap(), b"GGUF-FAKE", "the link resolves");
}

/// Write the manifest `name` in `man_dir`, listing `layers`.
fn write_manifest(man_dir: &Path, name: &str, layers: serde_json::Value) {
    fs::write(man_dir.join(name), serde_json::to_vec(&serde_json::json!({ "schemaVersion": 2, "layers": layers })).unwrap()).unwrap();
}

#[test]
fn regression_a_missing_blob_or_an_empty_digest_is_counted_failed() {
    // regression: both returned Ok(false), so neither was counted, and an empty digest was
    // not even printed.
    let ollama = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let man_dir = fake_ollama(ollama.path());
    write_manifest(&man_dir, "gone", serde_json::json!([{ "mediaType": MODEL_LAYER, "digest": "sha256:notthere" }]));
    write_manifest(&man_dir, "nodigest", serde_json::json!([{ "mediaType": MODEL_LAYER, "digest": "" }]));
    assert_eq!(import_ollama(ollama.path(), store.path()).unwrap(), Imported { linked: 1, failed: 2 });
    let err = import_one(&ollama.path().join("manifests"), &man_dir.join("gone"), &ollama.path().join("blobs"), store.path(), hard_link)
        .unwrap_err()
        .to_string();
    assert!(err.contains("missing blob") && err.contains("sha256:notthere"), "{err}");
}

#[test]
fn regression_a_manifest_with_no_layers_is_skipped_not_failed() {
    let ollama = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let man_dir = fake_ollama(ollama.path());
    write_manifest(&man_dir, "empty", serde_json::json!([]));
    // Names no model: neither linked nor failed (logged on stderr).
    assert_eq!(import_ollama(ollama.path(), store.path()).unwrap(), Imported { linked: 1, failed: 0 });
    let blobs = ollama.path().join("blobs");
    assert!(!import_one(&ollama.path().join("manifests"), &man_dir.join("empty"), &blobs, store.path(), hard_link).unwrap());
}

/// Import with `link`, re-pull the model as a new blob (the manifest names it; the old
/// blob is deleted when `delete_old`), import again: the destination is repaired to the new
/// blob, and the re-import still counts it linked.
fn stale_link_is_repaired(link: HardLink, delete_old: bool) {
    let ollama = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let man_dir = fake_ollama(ollama.path());
    assert_eq!(import_with(ollama.path(), store.path(), link).unwrap(), Imported { linked: 1, failed: 0 });
    let dest = store.path().join("ollama").join("llama3.2-latest.gguf");
    let blobs = ollama.path().join("blobs");
    fs::write(blobs.join("sha256-new456"), b"GGUF-NEWER-BLOB").unwrap();
    write_manifest(&man_dir, "latest", serde_json::json!([{ "mediaType": MODEL_LAYER, "digest": "sha256:new456" }]));
    if delete_old {
        fs::remove_file(blobs.join("sha256-abc123def")).unwrap();
    }
    // A symlink to the deleted blob dangles; a hard link still holds the old blob's file.
    let dangling = delete_old && fs::symlink_metadata(&dest).unwrap().file_type().is_symlink();
    let why = if dangling { "a dangling link" } else { "it linked an older blob" };
    assert_eq!(link_state(&dest, &blobs.join("sha256-new456")).unwrap(), LinkState::Stale(why.to_string()));
    assert_eq!(import_with(ollama.path(), store.path(), link).unwrap(), Imported { linked: 1, failed: 0 });
    assert_eq!(fs::read(&dest).unwrap(), b"GGUF-NEWER-BLOB", "repaired to the blob the manifest names now");
    assert_eq!(link_state(&dest, &blobs.join("sha256-new456")).unwrap(), LinkState::Current);
}

#[test]
fn regression_a_stale_hard_link_is_repaired_on_reimport() {
    // regression: an existing destination counted as imported whatever it linked, so a
    // re-pulled model kept serving its old weights.
    stale_link_is_repaired(hard_link, false);
    stale_link_is_repaired(hard_link, true);
}

#[cfg(unix)]
#[test]
fn regression_a_stale_or_dangling_symlink_is_repaired_on_reimport() {
    // regression: a dangling link failed the re-import (the link name was taken), and a
    // link to an older blob was kept.
    stale_link_is_repaired(cross_device, false);
    stale_link_is_repaired(cross_device, true);
}

/// Windows: the fallback is `symlink_file`, which needs the symlink privilege (an elevated
/// shell, as on GitHub's runners, or Developer Mode). Without it the test says so and
/// returns: the privilege is the machine's, not something a test can grant.
#[cfg(windows)]
#[test]
fn regression_the_windows_symlink_fallback_links_and_repairs() {
    let probe = tempfile::tempdir().unwrap();
    fs::write(probe.path().join("t"), b"x").unwrap();
    if let Err(e) = std::os::windows::fs::symlink_file(probe.path().join("t"), probe.path().join("l")) {
        eprintln!("skip: this account cannot create symlinks ({e}); run elevated or with Developer Mode");
        return;
    }
    stale_link_is_repaired(cross_device, false);
    stale_link_is_repaired(cross_device, true);
}

#[test]
fn blob_path_colon_to_dash() {
    let root = PathBuf::from("blobs");
    let p = blob_path(&root, "sha256:deadbeef");
    assert_eq!(p, root.join("sha256-deadbeef"));
}
