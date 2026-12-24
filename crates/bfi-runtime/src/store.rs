//! Model store: list installed models, resolve paths, model aliases.
//!
//! The store holds pulled GGUFs (`<repo-->/resolve/main/<file>.gguf`) and tenant artifacts
//! (`tenant/<artifactId>/` with a `manifest.json`, see [`crate::manifest`]); [`scan_store`]
//! is the one walk over it, for `bfi ls`, `GET /v1/models` and model resolution alike.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use bfi_models::lora::ADAPTER_BASE_MISSING;
use bfi_models::LoraError;

use crate::engine::{EngineOptions, LoraDir};
use crate::manifest::{Provenance, MANIFEST_FILE, TENANT_DIR};

mod resolve;
mod tenant;

pub use resolve::{Resolved, Unresolved};

/// The model store directory: `~/.builderforce/models/`.
pub fn models_dir() -> PathBuf {
    bf_home::env_or_home("BFI_MODELS_DIR", "models")
}

/// Path to a model by name or alias.
/// First checks if it's an existing path, then looks in models_dir.
pub fn model_path(name: &str) -> PathBuf {
    let p = PathBuf::from(name);
    if p.exists() {
        return p;
    }

    // Try exact name in models_dir
    let in_store = models_dir().join(name);
    if in_store.exists() {
        return in_store;
    }

    // Try resolving alias
    if let Ok(aliases) = aliases() {
        if let Some(resolved) = aliases.get(name) {
            let resolved_path = models_dir().join(resolved);
            if resolved_path.exists() {
                return resolved_path;
            }
        }
    }

    // Fall back: assume it's a HuggingFace repo
    // Format: "org/model:quant" -> "org--model/resolve/main/gguf/quant.gguf"
    if name.contains('/') && !name.contains("--") {
        let parts: Vec<&str> = name.split(':').collect();
        let repo = parts[0];
        let quant = parts.get(1).unwrap_or(&"gguf");
        let model_dir = repo.replace('/', "--");
        return models_dir()
            .join(&model_dir)
            .join("resolve")
            .join("main")
            .join(format!("{}.gguf", quant));
    }

    in_store
}

/// An installed model entry.
#[derive(Debug, Clone, PartialEq)]
pub struct InstalledModel {
    /// Model name: the file stem, or `tenant/<artifactId>` for a tenant artifact.
    pub name: String,
    /// Full path to the GGUF file (an adapter's base GGUF for a `lora-adapter` artifact).
    pub path: PathBuf,
    /// File size in bytes (the base plus the adapter weights for an adapter).
    pub size: u64,
    /// The artifact's manifest, when the model is a tenant artifact.
    pub provenance: Option<Provenance>,
    /// The LoRA adapter loaded over `path` (a tenant `lora-adapter` artifact).
    pub adapter: Option<LoraDir>,
}

impl InstalledModel {
    /// The engine options this model loads under: `base` with this model's adapter, by
    /// [`options_with_adapter`]'s rule.
    pub fn engine_options(&self, base: &EngineOptions) -> EngineOptions {
        options_with_adapter(base, self.adapter.as_ref())
    }
}

/// The ONE adapter-precedence rule, for `bfi run|bench|bench-agent` and `bfi serve` alike:
/// an explicit adapter already in `base` (a `--adapter` flag given for this model) wins;
/// else the model's own (`own`, a tenant `lora-adapter` manifest's); else none.
pub fn options_with_adapter(base: &EngineOptions, own: Option<&LoraDir>) -> EngineOptions {
    let mut opts = base.clone();
    if opts.lora_adapter.is_none() {
        opts.lora_adapter = own.cloned();
    }
    opts
}

/// A directory in the store that is not served, and why (a bad manifest, a format bfi
/// does not serve, an adapter whose base is not installed). Reported, never dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreRefusal {
    pub path: PathBuf,
    pub reason: String,
    /// The model name the directory would be served under (`tenant/<artifactId>`), when its
    /// manifest was read.
    pub model: Option<String>,
}

impl StoreRefusal {
    /// The refusal as a typed adapter refusal: an adapter whose base is not installed
    /// ([`LoraError::BaseMissing`], `adapter_base_missing: …`). `None` for any other reason.
    pub fn adapter_refusal(&self) -> Option<LoraError> {
        let detail = self.reason.strip_prefix(ADAPTER_BASE_MISSING)?.strip_prefix(": ")?;
        Some(LoraError::BaseMissing(detail.to_string()))
    }
}

/// What a store scan found.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StoreScan {
    pub models: Vec<InstalledModel>,
    pub refused: Vec<StoreRefusal>,
}

impl StoreScan {
    /// The refusal of the tenant model named `name` (`tenant/<artifactId>`): its artifact is
    /// in the store, but is not served. One whose manifest could not be read has no model
    /// name, so it is found by its directory (`tenant/<dir>`).
    ///
    /// Only a refusal of a `<store>/tenant/<id>/` directory (its parent is `tenant`) is a
    /// tenant model's, so `bfi rm` and `bfi verify` never reach a folder outside it.
    pub fn refusal_of(&self, name: &str) -> Option<&StoreRefusal> {
        let artifacts = || self.refused.iter().filter(|r| is_tenant_artifact_dir(&r.path));
        artifacts().find(|r| r.model.as_deref() == Some(name)).or_else(|| {
            let dir = name.strip_prefix(TENANT_DIR)?.strip_prefix('/')?;
            artifacts().find(|r| r.model.is_none() && r.path.file_name().and_then(|f| f.to_str()) == Some(dir))
        })
    }

    /// The directory of the tenant artifact named `name`, served or refused.
    pub fn artifact_dir(&self, name: &str) -> Option<&Path> {
        self.models
            .iter()
            .filter(|m| m.name == name)
            .find_map(|m| m.provenance.as_ref().map(|p| p.dir.as_path()))
            .or_else(|| self.refusal_of(name).map(|r| r.path.as_path()))
    }
}

/// Whether `path` is a `tenant/<id>` directory: its parent is the store's `tenant`.
fn is_tenant_artifact_dir(path: &Path) -> bool {
    path.parent().and_then(Path::file_name).and_then(|f| f.to_str()) == Some(TENANT_DIR)
}

/// Every installed model in [`models_dir`].
pub fn list_models() -> Result<Vec<InstalledModel>> {
    list_models_in(&models_dir())
}

/// Every installed model under `dir` ([`scan_store`]'s models).
pub fn list_models_in(dir: &Path) -> Result<Vec<InstalledModel>> {
    Ok(scan_store(dir)?.models)
}

/// Scan the store: every `.gguf` file outside `tenant/`, and every `tenant/<id>/` directory
/// holding a `manifest.json` (a tenant artifact, read as a unit: see [`tenant`]). Only
/// `<store>/tenant/<id>/` is an artifact: a `manifest.json` anywhere else is just a file in
/// a plain model folder, and a `tenant/<id>/` without one (a download in progress) is
/// neither listed nor servable. Sorted by name, then path. A missing directory is an empty
/// store.
pub fn scan_store(dir: &Path) -> Result<StoreScan> {
    if !dir.is_dir() {
        return Ok(StoreScan::default());
    }
    let mut plain = Vec::new();
    walk(dir, &dir.join(TENANT_DIR), &mut plain)?;
    let mut artifacts = tenant_artifact_dirs(&dir.join(TENANT_DIR))?;
    plain.sort_by(|a, b| a.path.cmp(&b.path));
    artifacts.sort();
    let mut scan = tenant::resolve(dir, plain, artifacts);
    scan.models.sort_by(|a, b| a.name.cmp(&b.name).then(a.path.cmp(&b.path)));
    Ok(scan)
}

/// The artifact directories under `<store>/tenant`: each child directory with a
/// `manifest.json`. One without (a download in progress) is skipped.
fn tenant_artifact_dirs(tenant: &Path) -> Result<Vec<PathBuf>> {
    if !tenant.is_dir() {
        return Ok(Vec::new());
    }
    let mut dirs = Vec::new();
    for entry in std::fs::read_dir(tenant).with_context(|| format!("read {}", tenant.display()))? {
        let path = entry?.path();
        if path.is_dir() && path.join(MANIFEST_FILE).is_file() {
            dirs.push(path);
        }
    }
    Ok(dirs)
}

/// Plain `.gguf` models under `dir`, never descending into `tenant` (the store's
/// `tenant/`, read only by [`tenant_artifact_dirs`]).
fn walk(dir: &Path, tenant: &Path, plain: &mut Vec<InstalledModel>) -> Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            if path != tenant {
                walk(&path, tenant, plain)?;
            }
            continue;
        }
        if path.extension().and_then(|s| s.to_str()) != Some("gguf") {
            continue;
        }
        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("unknown").to_string();
        let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
        plain.push(InstalledModel { name, path, size, provenance: None, adapter: None });
    }
    Ok(())
}

/// Alias mapping: user alias -> HF path.
pub type AliasMap = std::collections::HashMap<String, String>;

/// Load aliases.toml from the model store.
/// Returns an empty map if the file doesn't exist.
pub fn aliases() -> Result<AliasMap> {
    let path = models_dir().join("aliases.toml");
    if !path.exists() {
        return Ok(AliasMap::new());
    }

    let content = std::fs::read_to_string(&path)?;
    let mut map = AliasMap::new();

    // Simple TOML parser for aliases section
    // Format:
    // [aliases]
    // bonsai2:27b = "prism-ml/Ternary-Bonsai-2-27B-gguf:PTQ1_0"
    // qwen3:1.7b = "Qwen/Qwen3-1.7B-GGUF:Q4_K_M"

    let mut in_aliases = false;
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[aliases]" {
            in_aliases = true;
            continue;
        }
        if line.starts_with('[') && in_aliases {
            // Entered a new section
            break;
        }
        if in_aliases {
            if let Some((key, value)) = line.split_once('=') {
                let key = key.trim().trim_matches('"').to_string();
                let value = value.trim().trim_matches('"').to_string();
                if !key.is_empty() && !value.is_empty() {
                    map.insert(key, value);
                }
            }
        }
    }

    Ok(map)
}

#[cfg(test)]
mod tests {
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
}
