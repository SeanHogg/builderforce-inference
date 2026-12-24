//! The ONE resolution of a model name to what loads, for `bfi run|bench|bench-agent` and
//! `bfi serve` alike ([`StoreScan::resolve`]).

use std::path::PathBuf;

use super::{model_path, models_dir, options_with_adapter, InstalledModel, StoreRefusal, StoreScan};
use crate::engine::{EngineOptions, LoraDir};
use crate::manifest::TENANT_DIR;

/// A model a name resolved to: its GGUF, the adapter it brings (a tenant `lora-adapter`
/// artifact's), and the journey trace of the tenant artifact it is (its manifest's
/// `traceId`).
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    pub path: PathBuf,
    pub adapter: Option<LoraDir>,
    pub trace_id: Option<String>,
}

impl Resolved {
    fn plain(path: PathBuf) -> Self {
        Self { path, adapter: None, trace_id: None }
    }

    fn of(model: &InstalledModel) -> Self {
        Self {
            path: model.path.clone(),
            adapter: model.adapter.clone(),
            trace_id: model.provenance.as_ref().and_then(|p| p.manifest.trace_id.clone()),
        }
    }

    /// The engine options it loads under: `base` with its own adapter, by the one adapter
    /// rule ([`options_with_adapter`]: an explicit adapter in `base` wins).
    pub fn engine_options(&self, base: &EngineOptions) -> EngineOptions {
        options_with_adapter(base, self.adapter.as_ref())
    }
}

/// Why a name resolved to nothing that loads.
#[derive(Debug, Clone, PartialEq)]
pub enum Unresolved {
    /// A tenant model whose artifact the store refused (its directory is never loaded as a
    /// model file); [`StoreRefusal::adapter_refusal`] says when its base is missing.
    Refused(StoreRefusal),
    /// Nothing by that name; `path` is where it would be ([`model_path`]).
    NotFound(PathBuf),
}

impl StoreScan {
    /// Resolve `name`: a tenant model (`tenant/<artifactId>`) first, never as a path; then a
    /// refused tenant model, as its refusal; then a path or store name ([`model_path`]);
    /// then an installed model's name (`/v1/models` and `bfi ls` list file stems; pulled
    /// files sit in repo subdirectories).
    pub fn resolve(&self, name: &str) -> Result<Resolved, Unresolved> {
        let by_name = || self.models.iter().find(|m| m.name == name);
        if let Some(tenant) = by_name().filter(|m| m.provenance.is_some()) {
            return Ok(Resolved::of(tenant));
        }
        if let Some(refusal) = self.refusal_of(name) {
            return Err(Unresolved::Refused(refusal.clone()));
        }
        // A tenant name the store does not hold is not found: never read as a path or a
        // Hugging Face repo (`tenant/<id>` would otherwise reach the store's files).
        if name.strip_prefix(TENANT_DIR).is_some_and(|rest| rest.starts_with('/')) {
            return Err(Unresolved::NotFound(models_dir().join(name)));
        }
        let path = model_path(name);
        if path.exists() {
            return Ok(Resolved::plain(path));
        }
        by_name().map(Resolved::of).ok_or(Unresolved::NotFound(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{ArtifactManifest, Provenance};

    fn tenant(name: &str, path: &str, adapter: Option<&str>, trace: Option<&str>) -> InstalledModel {
        let mut manifest =
            ArtifactManifest::from_json(br#"{"id":"x","tenantId":1,"format":"gguf","architecture":"qwen3","license":"mit"}"#).unwrap();
        manifest.trace_id = trace.map(str::to_string);
        InstalledModel {
            name: name.into(),
            path: path.into(),
            size: 1,
            provenance: Some(Provenance { manifest, dir: "store/tenant/x".into() }),
            adapter: adapter.map(LoraDir::new),
        }
    }

    #[test]
    fn regression_one_resolution_for_run_and_serve() {
        let plain = InstalledModel { name: "Q4_bfi_resolve_test".into(), path: "store/a--b/Q4.gguf".into(), size: 1, provenance: None, adapter: None };
        let refused = StoreRefusal { path: "store/tenant/l2".into(), reason: "adapter_base_missing: tenant/b9".into(), model: Some("tenant/l2".into()) };
        let unread = StoreRefusal { path: "store/tenant/broken".into(), reason: "manifest.json: eof".into(), model: None };
        let scan = StoreScan {
            models: vec![tenant("tenant/l1", "store/base.gguf", Some("store/tenant/l1"), Some("ab")), plain],
            refused: vec![refused.clone(), unread.clone()],
        };

        // A tenant adapter: its base GGUF, its adapter, its trace; the flag rule applies.
        let hit = scan.resolve("tenant/l1").unwrap();
        assert_eq!(hit, Resolved { path: "store/base.gguf".into(), adapter: Some(LoraDir::new("store/tenant/l1")), trace_id: Some("ab".into()) });
        assert_eq!(hit.engine_options(&EngineOptions::default()).lora_adapter, hit.adapter);
        let flag = EngineOptions { lora_adapter: Some(LoraDir::new("flag")), ..EngineOptions::default() };
        assert_eq!(hit.engine_options(&flag).lora_adapter, Some(LoraDir::new("flag")), "an explicit adapter wins");

        // A refused tenant model is its refusal, typed when the base is missing.
        let Err(Unresolved::Refused(r)) = scan.resolve("tenant/l2") else { panic!("refused") };
        assert_eq!(r, refused);
        assert!(r.adapter_refusal().is_some());
        // One whose manifest could not be read is found by its directory name.
        assert_eq!(scan.resolve("tenant/broken"), Err(Unresolved::Refused(unread)));

        // A plain model by its listed name; nothing by an unknown one.
        assert_eq!(scan.resolve("Q4_bfi_resolve_test").unwrap(), Resolved::plain("store/a--b/Q4.gguf".into()));
        assert!(matches!(scan.resolve("ghost_bfi_resolve_test"), Err(Unresolved::NotFound(_))));
    }

    #[test]
    fn regression_an_unknown_tenant_name_is_not_found_never_a_path() {
        // `Cargo.toml` exists in the test's working directory: as a plain name it resolves
        // as a path, but under `tenant/` nothing the store does not hold is ever read.
        let scan = StoreScan::default();
        assert!(scan.resolve("Cargo.toml").is_ok(), "a path still resolves as a path");
        // Before, a tenant name fell through to `model_path` and was read as a Hugging Face
        // repo (`tenant--Cargo.toml/resolve/main/…`); now it is the store's own name.
        assert_eq!(scan.resolve("tenant/Cargo.toml"), Err(Unresolved::NotFound(models_dir().join("tenant/Cargo.toml"))));
        assert!(matches!(scan.resolve("tenant/../Cargo.toml"), Err(Unresolved::NotFound(_))));
    }
}
