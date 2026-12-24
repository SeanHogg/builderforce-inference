//! Tenant artifacts in the store: a directory with a `manifest.json` is one artifact.
//!
//! - `gguf` → a model named `tenant/<artifactId>` (its `.gguf` file).
//! - `lora-adapter` → a model named `tenant/<artifactId>` that loads its BASE plus the
//!   adapter. The base is the artifact `adapterOf` (else `base.artifactId`) names, or the
//!   pulled GGUF of `base.hfRepo` (that repo, or its `-GGUF` twin, under the store).
//! - any other format → refused with the reason (bfi does not serve it).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use bfi_models::lora::{ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE};
use bfi_models::LoraError;

use super::{InstalledModel, StoreRefusal, StoreScan};
use crate::engine::LoraDir;
use crate::manifest::{tenant_model_name, ArtifactFormat, ArtifactManifest, Provenance, MANIFEST_FILE};

/// Store directory names a Hugging Face repo's GGUF may be pulled under: the repo itself,
/// or the conventional `-GGUF` repo beside a transformers one (compared case-insensitively).
const GGUF_REPO_SUFFIXES: &[&str] = &["", "-gguf"];

/// `plain` and `artifact_dirs` sorted by path.
pub(super) fn resolve(store: &Path, plain: Vec<InstalledModel>, artifact_dirs: Vec<PathBuf>) -> StoreScan {
    let mut refused = Vec::new();
    let mut manifests = Vec::new();
    for dir in artifact_dirs {
        // A folder whose name is not UTF-8 names no artifact id: refused, never read as "".
        let folder = dir.file_name().and_then(|n| n.to_str()).ok_or_else(|| format!("folder name {:?} is not UTF-8", dir.file_name()));
        let read = folder.and_then(|folder| {
            let bytes = std::fs::read(dir.join(MANIFEST_FILE)).map_err(|e| format!("{MANIFEST_FILE}: {e}"))?;
            ArtifactManifest::from_json_in(folder, &bytes)
        });
        match read {
            Ok(m) => manifests.push((dir, m)),
            Err(reason) => refused.push(StoreRefusal { path: dir, reason, model: None }),
        }
    }

    let mut tenant_ggufs: HashMap<String, InstalledModel> = HashMap::new();
    let mut tenant = Vec::new();
    for (dir, m) in manifests.iter().filter(|(_, m)| m.format == ArtifactFormat::Gguf) {
        match gguf_in(dir, m) {
            Ok((path, size)) => {
                let model = InstalledModel {
                    name: m.model_name(),
                    path,
                    size,
                    provenance: Some(Provenance { manifest: m.clone(), dir: dir.clone() }),
                    adapter: None,
                };
                tenant_ggufs.insert(m.id.clone(), model.clone());
                tenant.push(model);
            }
            Err(reason) => refused.push(StoreRefusal { path: dir.clone(), reason, model: Some(m.model_name()) }),
        }
    }
    for (dir, m) in manifests.into_iter().filter(|(_, m)| m.format != ArtifactFormat::Gguf) {
        let model = Some(m.model_name());
        if !m.format.served_by_bfi() {
            let reason = format!("format {} is not served by bfi (gguf and lora-adapter are)", m.format.id());
            refused.push(StoreRefusal { path: dir, reason, model });
            continue;
        }
        match adapter_model(store, &dir, m, &plain, &tenant_ggufs) {
            Ok(served) => tenant.push(served),
            Err(reason) => refused.push(StoreRefusal { path: dir, reason, model }),
        }
    }
    let mut models = plain;
    models.extend(tenant);
    StoreScan { models, refused }
}

/// A `lora-adapter` artifact as a servable model over its installed base.
fn adapter_model(
    store: &Path,
    dir: &Path,
    m: ArtifactManifest,
    plain: &[InstalledModel],
    tenant_ggufs: &HashMap<String, InstalledModel>,
) -> Result<InstalledModel, String> {
    for file in [ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE] {
        if !dir.join(file).is_file() {
            return Err(format!("lora-adapter artifact has no {file}"));
        }
    }
    // A missing base is exactly `adapter_base_missing: <base ref>` ([`LoraError::BaseMissing`]):
    // the ref the manifest names (`tenant/<artifactId>` or the hfRepo) and nothing after it,
    // since a host takes the rest as the ref to download. The human hint is printed by
    // `bfi ls`, `bfi run` and the `bfi serve` log, never put in the coded message.
    let missing = |base_ref: String| LoraError::BaseMissing(base_ref).to_string();
    let base = match m.base_artifact() {
        Some(id) => tenant_ggufs.get(id).ok_or_else(|| missing(tenant_model_name(id)))?,
        None => {
            let repo = m.base.as_ref().and_then(|b| b.hf_repo.as_deref()).ok_or("the manifest names no base")?;
            pulled_gguf(store, repo, plain).ok_or_else(|| missing(repo.to_string()))?
        }
    };
    let weights = std::fs::metadata(dir.join(ADAPTER_WEIGHTS_FILE)).map(|md| md.len()).unwrap_or(0);
    Ok(InstalledModel {
        name: m.model_name(),
        path: base.path.clone(),
        size: base.size + weights,
        adapter: Some(LoraDir { dir: dir.to_path_buf(), architecture: Some(m.architecture.clone()) }),
        provenance: Some(Provenance { manifest: m, dir: dir.to_path_buf() }),
    })
}

/// The artifact's GGUF: the first file its manifest lists with a `.gguf` extension (any
/// case) that is on disk, at any depth inside `dir` and never outside it, by its path or
/// through a symlink ([`crate::manifest::ArtifactFile::path_in`]). A `.gguf` the manifest
/// does not list is never loaded. Else the refusal reason.
fn gguf_in(dir: &Path, m: &ArtifactManifest) -> Result<(PathBuf, u64), String> {
    for f in m.files.iter().filter(|f| f.is_gguf()) {
        let path = f.path_in(dir)?;
        if path.is_file() {
            let size = std::fs::metadata(&path).map_err(|e| format!("read {}: {e}", path.display()))?.len();
            return Ok((path, size));
        }
    }
    Err("gguf artifact has no listed .gguf file on disk".into())
}

/// The first pulled GGUF (by path) under the store directory of `repo` or its `-GGUF` twin.
fn pulled_gguf<'a>(store: &Path, repo: &str, plain: &'a [InstalledModel]) -> Option<&'a InstalledModel> {
    let stem = repo.replace('/', "--").to_ascii_lowercase();
    let wanted: Vec<String> = GGUF_REPO_SUFFIXES.iter().map(|s| format!("{stem}{s}")).collect();
    plain.iter().find(|model| {
        model
            .path
            .strip_prefix(store)
            .ok()
            .and_then(|rel| rel.components().next())
            .and_then(|c| c.as_os_str().to_str())
            .is_some_and(|top| wanted.contains(&top.to_ascii_lowercase()))
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use bfi_models::lora::ADAPTER_BASE_MISSING;
    use serde_json::json;

    use super::super::scan_store;
    use super::*;
    use crate::manifest::tests::adapter_manifest;

    fn write(path: &Path, bytes: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    fn gguf_manifest(id: &str) -> serde_json::Value {
        json!({
            "id": id, "tenantId": 42, "format": "gguf", "architecture": "qwen3",
            "files": [{ "path": "model.gguf", "sha256": "a".repeat(64), "bytes": 4 }],
            "license": "apache-2.0", "provenance": {}
        })
    }

    fn adapter_dir(store: &Path, manifest: &serde_json::Value) -> PathBuf {
        let dir = store.join("tenant").join(manifest["id"].as_str().unwrap());
        write(&dir.join(MANIFEST_FILE), manifest.to_string().as_bytes());
        write(&dir.join(ADAPTER_CONFIG_FILE), br#"{"r":8}"#);
        write(&dir.join(ADAPTER_WEIGHTS_FILE), &[0u8; 16]);
        dir
    }

    #[test]
    fn a_tenant_gguf_and_an_adapter_over_it_are_listed_with_provenance() {
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        write(&s.join("org--m").join("resolve").join("main").join("Q4.gguf"), b"GGUF");
        write(&s.join("tenant").join("art_base1").join(MANIFEST_FILE), gguf_manifest("art_base1").to_string().as_bytes());
        write(&s.join("tenant").join("art_base1").join("model.gguf"), b"GGUFbase");
        let lora = adapter_dir(s, &adapter_manifest());

        let scan = scan_store(s).unwrap();
        assert!(scan.refused.is_empty(), "{:?}", scan.refused);
        let names: Vec<&str> = scan.models.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["Q4", "tenant/art_base1", "tenant/art_lora1"]);
        let base = &scan.models[1];
        assert_eq!(base.path, s.join("tenant").join("art_base1").join("model.gguf"));
        assert_eq!(base.provenance.as_ref().unwrap().manifest.format, ArtifactFormat::Gguf);
        let adapter = &scan.models[2];
        assert_eq!(adapter.path, base.path, "an adapter loads its base GGUF");
        assert_eq!(adapter.size, 8 + 16, "base + adapter weights");
        assert_eq!(adapter.adapter, Some(LoraDir { dir: lora, architecture: Some("qwen3".into()) }));
        assert_eq!(adapter.provenance.as_ref().unwrap().to_json()["adapterOf"], "art_base1");
        let opts = adapter.engine_options(&crate::EngineOptions::default());
        assert_eq!(opts.lora_adapter, adapter.adapter);
        assert_eq!(base.engine_options(&crate::EngineOptions::default()).lora_adapter, None);
    }

    #[test]
    fn an_adapter_over_a_pulled_hf_repo_finds_its_gguf_twin() {
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        write(&s.join("Qwen--Qwen3-0.6B-GGUF").join("resolve").join("main").join("Q8_0.gguf"), b"GGUF");
        let mut m = adapter_manifest();
        m.as_object_mut().unwrap().remove("adapterOf");
        adapter_dir(s, &m);
        let scan = scan_store(s).unwrap();
        assert!(scan.refused.is_empty(), "{:?}", scan.refused);
        let lora = scan.models.iter().find(|m| m.name == "tenant/art_lora1").unwrap();
        assert!(lora.path.ends_with("Q8_0.gguf"), "{}", lora.path.display());
    }

    #[test]
    fn what_cannot_be_served_is_reported_not_dropped() {
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        adapter_dir(s, &adapter_manifest()); // base art_base1 is not installed
        write(&s.join("tenant").join("bad").join(MANIFEST_FILE), b"{not json");
        let mut evermind = gguf_manifest("art_ev");
        evermind["format"] = json!("evermind");
        write(&s.join("tenant").join("art_ev").join(MANIFEST_FILE), evermind.to_string().as_bytes());
        // A gguf artifact's files are not also listed as plain models.
        write(&s.join("tenant").join("art_ev").join("stray.gguf"), b"GGUF");

        let scan = scan_store(s).unwrap();
        assert!(scan.models.is_empty(), "{:?}", scan.models);
        let reasons: Vec<&str> = scan.refused.iter().map(|r| r.reason.as_str()).collect();
        assert_eq!(scan.refused.len(), 3, "{reasons:?}");
        // regression: the coded reason is exactly the code and the base ref.
        assert!(reasons.iter().any(|r| *r == "adapter_base_missing: tenant/art_base1"), "{reasons:?}");
        assert!(reasons.iter().any(|r| r.starts_with(MANIFEST_FILE)), "{reasons:?}");
        assert!(reasons.iter().any(|r| r.contains("format evermind is not served")), "{reasons:?}");
    }

    #[test]
    fn regression_a_missing_base_is_refused_with_the_adapter_base_missing_code() {
        let store = tempfile::tempdir().unwrap();
        adapter_dir(store.path(), &adapter_manifest());
        let scan = scan_store(store.path()).unwrap();
        assert_eq!(scan.refused.len(), 1, "{:?}", scan.refused);
        // regression: no trailer after the ref (a UI takes the rest as the download ref).
        assert_eq!(scan.refused[0].reason, format!("{ADAPTER_BASE_MISSING}: tenant/art_base1"));
    }

    #[test]
    fn regression_a_refused_tenant_model_is_found_by_name_as_a_typed_base_missing_refusal() {
        let store = tempfile::tempdir().unwrap();
        let dir = adapter_dir(store.path(), &adapter_manifest());
        let scan = scan_store(store.path()).unwrap();
        let refusal = scan.refusal_of("tenant/art_lora1").expect("the adapter's refusal, by its model name");
        assert_eq!(refusal.path, dir);
        assert_eq!(
            refusal.adapter_refusal(),
            Some(LoraError::BaseMissing("tenant/art_base1".into()))
        );
        assert_eq!(scan.artifact_dir("tenant/art_lora1"), Some(dir.as_path()));
    }

    #[test]
    fn regression_a_missing_hf_base_is_named_by_its_repo_alone() {
        let store = tempfile::tempdir().unwrap();
        let mut m = adapter_manifest();
        m.as_object_mut().unwrap().remove("adapterOf");
        adapter_dir(store.path(), &m);
        let scan = scan_store(store.path()).unwrap();
        assert_eq!(scan.refused[0].reason, "adapter_base_missing: Qwen/Qwen3-0.6B");
    }

    #[test]
    fn regression_a_nested_gguf_is_found_and_the_artifact_dir_is_recorded() {
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        let dir = s.join("tenant").join("art_n");
        let mut m = gguf_manifest("art_n");
        m["files"][0]["path"] = json!("sub/model.gguf");
        write(&dir.join(MANIFEST_FILE), m.to_string().as_bytes());
        write(&dir.join("sub").join("model.gguf"), b"GGUF");
        let scan = scan_store(s).unwrap();
        assert!(scan.refused.is_empty(), "{:?}", scan.refused);
        assert_eq!(scan.models[0].path, dir.join("sub").join("model.gguf"));
        assert_eq!(scan.models[0].provenance.as_ref().unwrap().dir, dir, "the artifact, not the file's folder");
    }

    #[test]
    fn regression_a_manifest_path_outside_the_artifact_is_refused_and_never_read() {
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        write(&s.join("tenant").join("x.gguf"), b"GGUF"); // what "../x.gguf" would reach
        let dir = s.join("tenant").join("art_esc");
        let mut m = gguf_manifest("art_esc");
        m["files"][0]["path"] = json!("../x.gguf");
        write(&dir.join(MANIFEST_FILE), m.to_string().as_bytes());
        let scan = scan_store(s).unwrap();
        assert!(scan.models.iter().all(|m| m.name != "tenant/art_esc"), "{:?}", scan.models);
        let refusal = scan.refused.iter().find(|r| r.path == dir).expect("refused with a reason");
        assert!(refusal.reason.contains("leaves the artifact directory"), "{}", refusal.reason);
    }

    #[test]
    fn regression_a_manifest_naming_another_folder_or_no_files_is_refused_not_served() {
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        // Served before: the folder `evil` claiming to be `art_base1`, and a manifest listing no files.
        write(&s.join("tenant").join("evil").join(MANIFEST_FILE), gguf_manifest("art_base1").to_string().as_bytes());
        write(&s.join("tenant").join("evil").join("model.gguf"), b"GGUF");
        let mut empty = gguf_manifest("art_empty");
        empty["files"] = json!([]);
        write(&s.join("tenant").join("art_empty").join(MANIFEST_FILE), empty.to_string().as_bytes());
        write(&s.join("tenant").join("art_empty").join("model.gguf"), b"GGUF");

        let scan = scan_store(s).unwrap();
        assert!(scan.models.is_empty(), "{:?}", scan.models);
        let evil = scan.refusal_of("tenant/evil").expect("refused by its folder");
        assert!(evil.reason.contains("not this folder"), "{}", evil.reason);
        let empty = scan.refusal_of("tenant/art_empty").expect("refused by its folder");
        assert!(empty.reason.contains("lists no files"), "{}", empty.reason);
    }

    #[test]
    fn regression_a_listed_gguf_matches_its_extension_in_any_case() {
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        let dir = s.join("tenant").join("art_up");
        let mut m = gguf_manifest("art_up");
        m["files"][0]["path"] = json!("Model.GGUF");
        write(&dir.join(MANIFEST_FILE), m.to_string().as_bytes());
        write(&dir.join("Model.GGUF"), b"GGUF");
        let scan = scan_store(s).unwrap();
        assert!(scan.refused.is_empty(), "{:?}", scan.refused);
        assert_eq!(scan.models[0].path, dir.join("Model.GGUF"));
    }

    #[test]
    fn regression_an_unlisted_gguf_is_never_loaded() {
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        let dir = s.join("tenant").join("art_x");
        write(&dir.join(MANIFEST_FILE), gguf_manifest("art_x").to_string().as_bytes()); // lists model.gguf
        write(&dir.join("other.gguf"), b"GGUF");
        let scan = scan_store(s).unwrap();
        assert!(scan.models.is_empty(), "{:?}", scan.models);
        let refusal = scan.refusal_of("tenant/art_x").expect("refused");
        assert!(refusal.reason.contains("no listed .gguf file"), "{}", refusal.reason);
    }

    #[cfg(unix)]
    #[test]
    fn regression_a_listed_gguf_symlinked_out_of_the_artifact_is_refused() {
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        write(&s.join("elsewhere.gguf"), b"GGUF");
        let dir = s.join("tenant").join("art_ln");
        write(&dir.join(MANIFEST_FILE), gguf_manifest("art_ln").to_string().as_bytes());
        std::os::unix::fs::symlink(s.join("elsewhere.gguf"), dir.join("model.gguf")).unwrap();
        let scan = scan_store(s).unwrap();
        assert!(scan.models.iter().all(|m| m.name != "tenant/art_ln"), "{:?}", scan.models);
        let refusal = scan.refusal_of("tenant/art_ln").expect("refused");
        assert!(refusal.reason.contains("resolves outside the artifact directory"), "{}", refusal.reason);
    }

    #[test]
    fn regression_a_missing_base_is_named_by_the_one_tenant_name_helper() {
        let store = tempfile::tempdir().unwrap();
        adapter_dir(store.path(), &adapter_manifest());
        let scan = scan_store(store.path()).unwrap();
        let expected = LoraError::BaseMissing(tenant_model_name("art_base1")).to_string();
        assert_eq!(scan.refused[0].reason, expected);
    }

    #[cfg(unix)]
    #[test]
    fn regression_a_non_utf8_folder_is_refused_not_read_as_an_empty_id() {
        use std::os::unix::ffi::OsStrExt;
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        let dir = s.join("tenant").join(std::ffi::OsStr::from_bytes(b"art_\xff"));
        write(&dir.join(MANIFEST_FILE), gguf_manifest("art_").to_string().as_bytes());
        write(&dir.join("model.gguf"), b"GGUF");
        let scan = scan_store(s).unwrap();
        assert!(scan.models.is_empty(), "{:?}", scan.models);
        assert!(scan.refused[0].reason.contains("is not UTF-8"), "{}", scan.refused[0].reason);
    }

    #[test]
    fn regression_plain_ggufs_list_as_before() {
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        write(&s.join("a--b").join("resolve").join("main").join("Q4_K_M.gguf"), b"GGUF");
        write(&s.join("a--b").join("resolve").join("main").join("notes.txt"), b"x");
        let scan = scan_store(s).unwrap();
        assert_eq!(scan.models.len(), 1);
        assert_eq!((scan.models[0].name.as_str(), scan.models[0].size), ("Q4_K_M", 4));
        assert!(scan.models[0].provenance.is_none() && scan.models[0].adapter.is_none());
        assert_eq!(scan_store(&s.join("missing")).unwrap(), StoreScan::default());
    }
}
