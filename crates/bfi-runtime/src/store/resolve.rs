//! The ONE resolution of a model name to what loads, for `bfi run|bench|bench-agent` and
//! `bfi serve` alike ([`StoreScan::resolve`]).

use std::path::{Path, PathBuf};

use anyhow::Context;
use bfi_gguf::model_files;

use super::pulled::pulled_by;
use super::root::StoreRoot;
use super::{model_path, models_dir, options_with_adapter, store_path, InstalledModel, StoreRefusal, StoreScan};
use crate::engine::{EngineOptions, LoraDir};
use crate::manifest::{tally, tenant_artifact_id};

/// A model a name resolved to: its GGUF, the adapter it brings (a tenant `lora-adapter`
/// artifact's), and the journey trace of the tenant artifact it is (its manifest's
/// `traceId`).
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    pub path: PathBuf,
    /// Where `path` was found, before any link was followed: a link pointed elsewhere since
    /// is another model by the same name.
    pub via: PathBuf,
    pub adapter: Option<LoraDir>,
    pub trace_id: Option<String>,
}

impl Resolved {
    fn plain(path: PathBuf) -> Self {
        Self { via: path.clone(), path, adapter: None, trace_id: None }
    }

    fn of(model: &InstalledModel) -> Self {
        Self {
            path: model.path.clone(),
            via: model.path.clone(),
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
    /// files sit in repo subdirectories); then the name it was pulled by (`org/name:quant`,
    /// [`pulled_by`]) or an alias of that.
    pub fn resolve(&self, name: &str) -> Result<Resolved, Unresolved> {
        self.resolve_with(name, &models_dir(), || {
            let path = model_path(name);
            if path.exists() { Ok(path) } else { Err(path) }
        })
    }

    /// [`Self::resolve`] for a name a client sent (`bfi serve`): never a local path. The
    /// name resolves in `store` only ([`store_path`], not the working directory), and only
    /// when the file sits in `store` ([`in_store`]). A tenant model resolves only by
    /// its exact `tenant/<id>` name from the scan, never as a file under `tenant/`. A path
    /// that resolves is the canonical path that was checked: what is opened is what was
    /// checked (a `.gguf` link resolves to its target, and is the result's `via`).
    pub fn resolve_in_store(&self, store: &Path, name: &str) -> Result<Resolved, Unresolved> {
        let mut via = None;
        let found = self.resolve_with(name, store, || {
            let path = store_path(name, store);
            if !path.exists() {
                return Err(path);
            }
            match in_store(&path, store) {
                Ok(Some(real)) => {
                    via = Some(path);
                    Ok(real)
                }
                Ok(None) => Err(path),
                Err(e) => {
                    eprintln!("bfi: {} is not resolved: {e:#}", path.display());
                    Err(path)
                }
            }
        })?;
        Ok(match via {
            Some(via) => Resolved { via, ..found },
            None => found,
        })
    }

    /// The one order: a served tenant model by name; a refused one, as its refusal; an
    /// unknown tenant name, not found; then `path_of` (a file that loads, or where it would
    /// be); then an installed model's listed name, and the name it was pulled by. Both are
    /// the scan's, which lists nothing that leads into `tenant/`. [`super::named_model`] has the
    /// same order.
    fn resolve_with(&self, name: &str, store: &Path, path_of: impl FnOnce() -> Result<PathBuf, PathBuf>) -> Result<Resolved, Unresolved> {
        // The one pass over the listed names, for the tenant check and the last resort alike.
        let listed = self.models.iter().inspect(|_| tally::model_name()).find(|m| m.name == name);
        if let Some(tenant) = listed.filter(|m| m.provenance.is_some()) {
            return Ok(Resolved::of(tenant));
        }
        if let Some(refusal) = self.refusal_of(name) {
            return Err(Unresolved::Refused(refusal.clone()));
        }
        // A tenant name the store does not hold is not found: never read as a path or a
        // Hugging Face repo (`tenant/<id>` would otherwise reach the store's files).
        if tenant_artifact_id(name).is_some() {
            return Err(Unresolved::NotFound(store.join(name)));
        }
        match path_of() {
            Ok(path) => Ok(Resolved::plain(path)),
            Err(path) => listed.or_else(|| pulled_by(&self.models, store, name)).map(Resolved::of).ok_or(Unresolved::NotFound(path)),
        }
    }
}

/// The canonical path of the existing file `path` when it sits in the store `store`, else
/// `None`: the folder it is in resolves (canonically, through any symlinked folder) inside
/// `store` and outside `<store>/tenant`, and the file itself does not resolve into
/// `<store>/tenant` ([`StoreRoot::is_tenants`], any letter case, and wherever a linked
/// `tenant` leads: a request name never reaches a tenant artifact's files, whatever the
/// filesystem's case rule). The file MAY be a symlink
/// out of the store: an import that fell back to a symlink (`bfi import ollama`) is a store
/// model, and its canonical path is the target. A folder route out (a symlinked subfolder,
/// `..`, an absolute name, an alias pointing elsewhere) is not.
///
/// Each part of a model in several is held to the same. Its other parts are looked for beside
/// the path returned, so where links lead to files that are not named as its parts side by
/// side, that is the first link itself, in its canonical folder.
fn in_store(path: &Path, store: &Path) -> anyhow::Result<Option<PathBuf>> {
    let root = StoreRoot::of(store)?;
    let folder = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => bf_home::canonicalize(parent)?,
        _ => return Ok(None),
    };
    let canonical = |file: &PathBuf| bf_home::canonicalize(file).with_context(|| format!("read {}", file.display()));
    let real = model_files(path).iter().map(canonical).collect::<anyhow::Result<Vec<_>>>()?;
    let inside = root.holds(&folder) && !root.is_tenants(&folder) && !real.iter().any(|file| root.is_tenants(file));
    let first_leads_to_all = real.len() == 1 || model_files(&real[0]) == real;
    let opened = if first_leads_to_all { real[0].clone() } else { folder.join(path.file_name().unwrap_or_default()) };
    Ok(inside.then_some(opened))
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
        assert_eq!(hit, Resolved {
            path: "store/base.gguf".into(),
            via: "store/base.gguf".into(),
            adapter: Some(LoraDir::new("store/tenant/l1")),
            trace_id: Some("ab".into()),
        });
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

    fn write(path: &Path, bytes: &[u8]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn regression_a_request_name_never_resolves_against_the_working_directory() {
        // `Cargo.toml` exists in the test's working directory. The CLI still reads it as a
        // local path; a server request name resolves in the store only.
        let store = tempfile::tempdir().unwrap();
        let scan = StoreScan::default();
        assert!(scan.resolve("Cargo.toml").is_ok(), "the CLI keeps its explicit local path");
        assert_eq!(scan.resolve_in_store(store.path(), "Cargo.toml"), Err(Unresolved::NotFound(store.path().join("Cargo.toml"))));
        // A file in the store resolves.
        write(&store.path().join("org--m").join("Q4.gguf"), b"GGUF");
        let via = store.path().join("org--m").join("Q4.gguf");
        let canonical = bf_home::canonicalize(&via).unwrap();
        assert_eq!(scan.resolve_in_store(store.path(), "org--m/Q4.gguf"), Ok(Resolved { via, ..Resolved::plain(canonical) }));
    }

    #[test]
    fn regression_a_request_path_resolves_to_the_canonical_path_that_was_checked() {
        // regression: the store check ran on the canonical path, then the joined (maybe
        // non-canonical) path was returned and opened.
        let store = tempfile::tempdir().unwrap();
        write(&store.path().join("org--m").join("Q4.gguf"), b"GGUF");
        let scan = StoreScan::default();
        let got = scan.resolve_in_store(store.path(), "org--m/../org--m/Q4.gguf").expect("in the store").path;
        assert_eq!(got, bf_home::canonicalize(&store.path().join("org--m").join("Q4.gguf")).unwrap());
        assert!(!got.components().any(|c| matches!(c, std::path::Component::ParentDir)), "{got:?}");
    }

    #[test]
    fn regression_a_request_name_never_leaves_the_store_or_reaches_tenant_files() {
        let root = tempfile::tempdir().unwrap();
        let store = root.path().join("store");
        write(&root.path().join("outside").join("m.gguf"), b"GGUF");
        write(&store.join("tenant").join("art_x").join("m.gguf"), b"GGUF");
        let scan = StoreScan::default();
        for name in ["../outside/m.gguf", "tenant/art_x/m.gguf", "Tenant/art_x/m.gguf", "TENANT/art_x/m.gguf"] {
            assert!(matches!(scan.resolve_in_store(&store, name), Err(Unresolved::NotFound(_))), "{name}");
        }
        let absolute = root.path().join("outside").join("m.gguf");
        assert!(matches!(scan.resolve_in_store(&store, absolute.to_str().unwrap()), Err(Unresolved::NotFound(_))), "an absolute name");
    }

    #[cfg(unix)]
    #[test]
    fn regression_a_symlinked_subfolder_out_of_the_store_does_not_resolve_but_a_linked_gguf_does() {
        let root = tempfile::tempdir().unwrap();
        let store = root.path().join("store");
        let outside = root.path().join("outside");
        write(&outside.join("m.gguf"), b"GGUF");
        std::fs::create_dir_all(&store).unwrap();
        std::os::unix::fs::symlink(&outside, store.join("sub")).unwrap();
        let scan = StoreScan::default();
        assert!(matches!(scan.resolve_in_store(&store, "sub/m.gguf"), Err(Unresolved::NotFound(_))), "a folder route out");
        // A GGUF that is itself a symlink (an import's fallback) is a store model.
        std::fs::create_dir_all(store.join("ollama")).unwrap();
        std::os::unix::fs::symlink(outside.join("m.gguf"), store.join("ollama").join("m.gguf")).unwrap();
        // It resolves to its canonical target: what was checked is what is opened.
        let target = bf_home::canonicalize(&outside.join("m.gguf")).unwrap();
        let via = store.join("ollama").join("m.gguf");
        assert_eq!(scan.resolve_in_store(&store, "ollama/m.gguf"), Ok(Resolved { via, ..Resolved::plain(target) }));
        // One linked into tenant/ is not.
        write(&store.join("tenant").join("art_x").join("w.gguf"), b"GGUF");
        std::os::unix::fs::symlink(store.join("tenant").join("art_x").join("w.gguf"), store.join("ollama").join("w.gguf")).unwrap();
        assert!(matches!(scan.resolve_in_store(&store, "ollama/w.gguf"), Err(Unresolved::NotFound(_))), "a link into tenant/");
    }

    /// Linux only: the filesystem there tells `Tenant` from `tenant`, which is where the
    /// walk and a request name used to disagree.
    #[cfg(target_os = "linux")]
    #[test]
    fn regression_a_link_into_a_tenant_lookalike_is_refused_by_the_walk_and_by_resolve_alike() {
        // regression: the walk refused a link only by `starts_with(<store>/tenant)`
        // (case-sensitive), so a link into `Tenant/` was listed by `bfi ls` and `/v1/models`
        // while a request for it was refused. Both now apply `under_store_tenant`.
        let store = tempfile::tempdir().unwrap();
        let s = store.path();
        write(&s.join("Tenant").join("x.gguf"), b"GGUF");
        std::os::unix::fs::symlink(s.join("Tenant").join("x.gguf"), s.join("sneak.gguf")).unwrap();
        let scan = super::super::scan_store(s).unwrap();
        assert!(scan.models.iter().all(|m| m.name != "sneak"), "the walk does not list it: {:?}", scan.models);
        let refusal = scan.refused.iter().find(|r| r.path == s.join("sneak.gguf")).expect("the walk refuses it");
        assert!(refusal.reason.contains("tenant/"), "{}", refusal.reason);
        assert!(matches!(scan.resolve_in_store(s, "sneak.gguf"), Err(Unresolved::NotFound(_))), "resolve refuses it too");
        assert!(matches!(scan.resolve_in_store(s, "sneak"), Err(Unresolved::NotFound(_))), "nor by a listed name");
    }
}
