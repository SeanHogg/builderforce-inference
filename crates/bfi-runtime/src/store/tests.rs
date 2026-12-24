use super::*;

#[test]
fn models_dir_default() {
    let dir = models_dir();
    assert_eq!(dir.file_name().and_then(|s| s.to_str()), Some("models"));
    assert_eq!(
        dir.parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str()),
        Some(".builderforce")
    );
}

#[test]
fn model_path_absolute() {
    // An absolute path should return itself if it exists
    let path = model_path("/tmp/test.gguf");
    // Won't exist in test, so returns fallback
    assert!(path.to_string_lossy().contains("test.gguf"));
}

#[test]
fn regression_an_explicit_adapter_wins_over_the_models_own() {
    let flag = LoraDir::new("flag-lora");
    let tenant = LoraDir::new("tenant-lora");
    let explicit = EngineOptions { lora_adapter: Some(flag.clone()), ..EngineOptions::default() };
    assert_eq!(options_with_adapter(&explicit, Some(&tenant)).lora_adapter, Some(flag.clone()), "the flag wins");
    assert_eq!(options_with_adapter(&EngineOptions::default(), Some(&tenant)).lora_adapter, Some(tenant.clone()));
    assert_eq!(options_with_adapter(&EngineOptions::default(), None).lora_adapter, None);
    let model = InstalledModel { name: "tenant/l1".into(), path: "b.gguf".into(), size: 0, provenance: None, adapter: Some(tenant) };
    assert_eq!(model.engine_options(&explicit).lora_adapter, Some(flag), "one rule for the store's models too");
}

#[test]
fn regression_only_a_missing_base_reads_as_an_adapter_refusal() {
    let refusal = |reason: &str| StoreRefusal { path: "tenant/l1".into(), reason: reason.into(), model: Some("tenant/l1".into()) };
    let missing = refusal(&LoraError::BaseMissing("tenant/b1".into()).to_string());
    assert_eq!(missing.adapter_refusal(), Some(LoraError::BaseMissing("tenant/b1".into())));
    assert_eq!(refusal("format evermind is not served by bfi (gguf and lora-adapter are)").adapter_refusal(), None);
    assert_eq!(refusal("manifest.json: adapter_base_missing in a parse error").adapter_refusal(), None);
}

#[test]
fn a_scan_finds_a_tenant_models_refusal_and_artifact_dir_by_name() {
    let refused = StoreRefusal { path: "s/tenant/l1".into(), reason: "x".into(), model: Some("tenant/l1".into()) };
    let unread = StoreRefusal { path: "s/tenant/bad".into(), reason: "manifest.json: eof".into(), model: None };
    let served = InstalledModel {
        name: "tenant/g1".into(),
        path: "s/tenant/g1/sub/m.gguf".into(),
        size: 1,
        provenance: Some(crate::manifest::Provenance {
            manifest: crate::manifest::ArtifactManifest::from_json(
                br#"{"id":"g1","tenantId":1,"format":"gguf","architecture":"qwen3","license":"mit"}"#,
            )
            .unwrap(),
            dir: "s/tenant/g1".into(),
        }),
        adapter: None,
    };
    let scan = StoreScan { models: vec![served], refused: vec![refused.clone(), unread] };
    assert_eq!(scan.refusal_of("tenant/l1"), Some(&refused));
    assert_eq!(scan.refusal_of("tenant/g1"), None);
    assert_eq!(scan.artifact_dir("tenant/g1"), Some(Path::new("s/tenant/g1")), "the artifact, not the file's folder");
    assert_eq!(scan.artifact_dir("tenant/l1"), Some(Path::new("s/tenant/l1")), "a refused artifact still has its dir");
    // regression: an artifact whose manifest could not be read is found by its directory.
    assert_eq!(scan.refusal_of("tenant/bad").map(|r| r.reason.as_str()), Some("manifest.json: eof"));
    assert_eq!(scan.artifact_dir("tenant/bad"), Some(Path::new("s/tenant/bad")));
    assert_eq!(scan.refusal_of("bad"), None, "only under its tenant name");
}

#[test]
fn regression_only_a_tenant_dir_refusal_is_a_tenant_models() {
    let outside = StoreRefusal { path: "s/org--m/l1".into(), reason: "x".into(), model: Some("tenant/l1".into()) };
    let unread = StoreRefusal { path: "s/org--m/bad".into(), reason: "y".into(), model: None };
    let scan = StoreScan { models: Vec::new(), refused: vec![outside, unread] };
    assert_eq!(scan.refusal_of("tenant/l1"), None, "not under tenant/");
    assert_eq!(scan.refusal_of("tenant/bad"), None);
    assert_eq!(scan.artifact_dir("tenant/bad"), None);
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn regression_a_manifest_outside_tenant_is_a_plain_model_folder() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    let folder = s.join("org--m").join("resolve").join("main");
    write(&folder.join(MANIFEST_FILE), br#"{"id":"main","tenantId":1,"format":"gguf","architecture":"qwen3","license":"mit","files":[{"path":"Q4.gguf","sha256":"a","bytes":4}]}"#);
    write(&folder.join("Q4.gguf"), b"GGUF");
    let scan = scan_store(s).unwrap();
    assert!(scan.refused.is_empty(), "{:?}", scan.refused);
    let names: Vec<(&str, bool)> = scan.models.iter().map(|m| (m.name.as_str(), m.provenance.is_some())).collect();
    assert_eq!(names, vec![("Q4", false)], "listed as a plain GGUF, never an artifact");
    assert_eq!(scan.artifact_dir("tenant/main"), None);
}

#[test]
fn regression_a_tenant_folder_without_a_manifest_is_not_listed() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    write(&s.join(TENANT_DIR).join("art_partial").join("model.gguf"), b"GGUF");
    write(&s.join(TENANT_DIR).join("art_partial").join("sub").join("more.gguf"), b"GGUF");
    let scan = scan_store(s).unwrap();
    assert!(scan.models.is_empty(), "a download in progress is not a model: {:?}", scan.models);
    assert!(scan.refused.is_empty(), "{:?}", scan.refused);
    assert_eq!(scan.artifact_dir("tenant/art_partial"), None, "nor servable or removable as an artifact");
}

#[test]
fn aliases_empty_when_missing() {
    let aliases = aliases().unwrap();
    assert!(aliases.is_empty());
}

#[test]
fn regression_a_plain_gguf_matches_its_extension_in_any_case() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    // regression: only a lowercase `.gguf` was listed.
    write(&s.join("a--b").join("Q4.GGUF"), b"GGUF");
    write(&s.join("a--b").join("Q8.gguf"), b"GGUF");
    write(&s.join("a--b").join("notes.gguf.txt"), b"x");
    let names: Vec<String> = scan_store(s).unwrap().models.into_iter().map(|m| m.name).collect();
    assert_eq!(names, vec!["Q4", "Q8"]);
}

#[test]
fn regression_the_tenant_folder_is_skipped_in_any_case() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    // regression: `Tenant/` (the same folder on Windows and macOS) was walked as plain models.
    write(&s.join("Tenant").join("art_partial").join("model.gguf"), b"GGUF");
    // Only at the store root: a repo folder named `tenant` deeper down is a plain folder.
    write(&s.join("org--m").join("tenant").join("Q4.gguf"), b"GGUF");
    // regression (L-c): on a case-sensitive filesystem `Tenant/` is NOT the store's
    // `tenant/` (which is all a tenant artifact can be read from), so it is a plain folder
    // and walked; where `tenant` opens `Tenant`, it is the same folder and skipped.
    let one_folder = s.join(TENANT_DIR).is_dir();
    let scan = scan_store(s).unwrap();
    let names: Vec<&str> = scan.models.iter().map(|m| m.name.as_str()).collect();
    let expected = if one_folder { vec!["Q4"] } else { vec!["Q4", "model"] };
    assert_eq!(names, expected, "{:?}", scan.models);
    assert!(scan.refused.is_empty(), "{:?}", scan.refused);
}

#[cfg(target_os = "linux")]
#[test]
fn regression_a_tenant_lookalike_folder_is_walked_where_the_filesystem_tells_them_apart() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    write(&s.join(TENANT_DIR).join("art_partial").join("model.gguf"), b"GGUF");
    write(&s.join("Tenant").join("Q8.gguf"), b"GGUF");
    write(&s.join("tenant.").join("Q5.gguf"), b"GGUF");
    let names: Vec<String> = scan_store(s).unwrap().models.into_iter().map(|m| m.name).collect();
    assert_eq!(names, vec!["Q5", "Q8"], "only the store's own tenant/ is skipped");
}

#[cfg(unix)]
#[test]
fn regression_the_walk_never_follows_a_symlink() {
    let store = tempfile::tempdir().unwrap();
    let elsewhere = tempfile::tempdir().unwrap();
    let s = store.path();
    write(&elsewhere.path().join("deep").join("Q4.gguf"), b"GGUF");
    write(&s.join(TENANT_DIR).join("art_partial").join("model.gguf"), b"GGUF");
    // regression: `is_dir()` followed each, so a link reached past the `tenant/` skip, into
    // another tree, or (to an ancestor) round a loop. A symlinked folder is never descended.
    std::os::unix::fs::symlink(s.join(TENANT_DIR), s.join("via-link")).unwrap();
    std::os::unix::fs::symlink(elsewhere.path(), s.join("outside")).unwrap();
    std::os::unix::fs::symlink(s, s.join("loop")).unwrap();
    // regression (H1): a symlinked GGUF FILE (an import's fallback) is listed, at its link
    // path with its target's size; one into `tenant/` is refused, never listed.
    std::os::unix::fs::symlink(elsewhere.path().join("deep").join("Q4.gguf"), s.join("linked.gguf")).unwrap();
    std::os::unix::fs::symlink(s.join(TENANT_DIR).join("art_partial").join("model.gguf"), s.join("sneak.gguf")).unwrap();
    std::os::unix::fs::symlink(s.join(TENANT_DIR), s.join("folder.gguf")).unwrap();
    std::os::unix::fs::symlink(elsewhere.path().join("gone.gguf"), s.join("dangling.gguf")).unwrap();
    let scan = scan_store(s).unwrap();
    let listed: Vec<(&str, &Path, u64)> = scan.models.iter().map(|m| (m.name.as_str(), m.path.as_path(), m.size)).collect();
    assert_eq!(listed, vec![("linked", s.join("linked.gguf").as_path(), 4)]);
    let mut refused: Vec<(&str, &str)> =
        scan.refused.iter().map(|r| (r.path.file_name().unwrap().to_str().unwrap(), r.reason.as_str())).collect();
    refused.sort();
    assert_eq!(refused.len(), 3, "{refused:?}");
    assert!(refused[0].0 == "dangling.gguf" && refused[0].1.contains("does not resolve to a file"), "{refused:?}");
    assert!(refused[1].0 == "folder.gguf" && refused[1].1.contains("resolves to a folder"), "{refused:?}");
    assert!(refused[2].0 == "sneak.gguf" && refused[2].1.contains("into the store's tenant/ folder"), "{refused:?}");
    // A link refusal is never taken for a tenant artifact's.
    assert_eq!(scan.refusal_of("sneak"), None, "its plain name is not a tenant name");
    assert_eq!(scan.refusal_of("tenant/sneak"), None);
    assert_eq!(scan.refusal_of("tenant/sneak.gguf"), None);
}
