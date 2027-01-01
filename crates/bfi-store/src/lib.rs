//! Model-store operations the `bfi` CLI and `bfi serve` share: Hugging Face resolve and
//! download ([`hf`]), and store listing and removal.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use bfi_runtime::{models_led_to, reported_aliases_in, scan_store, StoreRefusal, BASE_MISSING_HINT};

pub mod hf;

mod error;
mod named;
pub use error::StoreError;
pub use named::ls_lines;
use named::Named;

/// One installed model: the runtime's store entry (one store walk for listing, removal,
/// model resolution and `GET /v1/models`).
pub type StoreEntry = bfi_runtime::InstalledModel;

/// Every model under `dir` (pulled GGUFs and tenant artifacts). Missing dir → empty list.
pub fn list_store(dir: &Path) -> Result<Vec<StoreEntry>> {
    bfi_runtime::list_models_in(dir)
}

/// Delete a model by its name ([`find_in_store`]).
pub fn remove_from_store(dir: &Path, name: &str) -> Result<PathBuf> {
    find_in_store(dir, name)?.remove()
}

/// The model of a name, or of the stem, name or path of any of its files: one in several parts
/// whole, and one with a part missing as what is left of it. When no model has the name, or it is
/// an alias, what it leads to counts as much ([`models_led_to`]: a file in the store, or the
/// `org/name[:quant]` it was pulled by), read as it is and as what it is an alias of. An alias
/// that leads to no model either way leaves only a model listed by exactly that name, as it runs.
/// When these are more than one model, none is found, whichever of them the name runs: the error
/// lists a path for each, and a path is always one model's.
///
/// A tenant artifact is found as its whole directory — the one its provenance records (never
/// the folder its GGUF happens to sit in), served or refused; for an adapter that is the
/// adapter, never its base. It is selected only by its `tenant/<id>` name, never by a file.
pub fn find_in_store(dir: &Path, name: &str) -> Result<Found> {
    let scan = scan_store(dir)?;
    if let Some(artifact) = scan.artifact_dir(name) {
        return Ok(Found(Content::Artifact(artifact.to_path_buf())));
    }
    let models = Named::all(&scan);
    let mut found: Vec<&Named> = models.iter().filter(|model| model.answers_to(name)).collect();
    let by_path = found.iter().any(|model| model.is_at(name));
    if by_path {
        found.retain(|model| model.is_at(name));
    }
    let alias = if by_path { None } else { reported_aliases_in(dir).remove(name) };
    if found.is_empty() || alias.is_some() {
        let readings = [Some(name), alias.as_deref()].into_iter().flatten();
        let led: Vec<&Named> = readings.flat_map(|target| models_led_to(&models, Named::first_file, dir, target)).collect();
        if led.is_empty() {
            found.retain(|model| model.is_listed_as(name));
        }
        for model in led {
            if !found.iter().any(|other| std::ptr::eq(*other, model)) {
                found.push(model);
            }
        }
    }
    match found.as_slice() {
        [] => bail!(StoreError::NotFound(format!("model not found in store: {name}"))),
        [model] => Ok(Found(Content::Files(model.files.clone()))),
        several => {
            let first = several.iter().filter_map(|model| model.first_file());
            let paths: String = first.map(|file| format!("\n  {}", file.display())).collect();
            let count = several.len();
            bail!(StoreError::Ambiguous(format!(
                "{count} models in the store are named {name}, and none is removed; bfi rm the path of one:{paths}"
            )))
        }
    }
}

/// A model found in the store, to remove ([`find_in_store`]).
#[derive(Debug)]
pub struct Found(Content);

#[derive(Debug)]
enum Content {
    /// A tenant artifact's directory.
    Artifact(PathBuf),
    /// A model's files, the first part first.
    Files(Vec<PathBuf>),
}

impl Found {
    /// Whether `file`, however its path is written, goes when this model is removed.
    pub fn holds(&self, file: &Path) -> bool {
        let real = |path: &Path| bf_home::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let file = real(file);
        match &self.0 {
            Content::Artifact(dir) => file.starts_with(real(dir)),
            Content::Files(files) => files.iter().any(|own| real(own) == file),
        }
    }

    /// Remove it: the directory, or the first of the files, that went. The first part goes
    /// first, so a removal that stops leaves a model that is not whole, and is listed as that.
    pub fn remove(self) -> Result<PathBuf> {
        match self.0 {
            Content::Artifact(dir) => {
                fs::remove_dir_all(&dir).with_context(|| format!("remove {}", dir.display()))?;
                Ok(dir)
            }
            Content::Files(files) => {
                for file in &files {
                    fs::remove_file(file).with_context(|| format!("remove {}", file.display()))?;
                }
                files.into_iter().next().context("the model's files are gone")
            }
        }
    }
}

/// One listing row: name and size, plus a tenant artifact's provenance.
pub fn ls_line(m: &StoreEntry) -> String {
    let row = format!("{:<32} {}", m.name, bfi_runtime::format_bytes(m.size));
    match &m.provenance {
        Some(p) => format!("{row:<46} tenant · {}", p.summary()),
        None => row,
    }
}

/// One listing line (stderr) for what the store does not serve, with the reason. An adapter
/// whose base is missing keeps its coded reason (`adapter_base_missing: <base ref>`) and
/// adds the one human hint ([`BASE_MISSING_HINT`]).
pub fn ls_refusal_line(r: &StoreRefusal) -> String {
    let hint = if r.adapter_refusal().is_some() { format!("; {BASE_MISSING_HINT}") } else { String::new() };
    format!("bfi ls: not served: {} ({}{hint})", r.path.display(), r.reason)
}

#[cfg(test)]
mod found_tests;
#[cfg(test)]
mod same_name_tests;
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ls_on_empty_store() {
        let dir = tempfile::tempdir().unwrap();
        let models = list_store(dir.path()).unwrap();
        assert!(models.is_empty());
    }

    #[test]
    fn ls_on_missing_dir_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nope");
        let models = list_store(&missing).unwrap();
        assert!(models.is_empty());
    }

    #[test]
    fn ls_finds_gguf_and_rm_deletes() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("org--model").join("resolve").join("main");
        fs::create_dir_all(&nested).unwrap();
        let gguf = nested.join("Q4_K_M.gguf");
        fs::write(&gguf, b"GGUF").unwrap();
        fs::write(nested.join("notes.txt"), b"x").unwrap();

        let models = list_store(dir.path()).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "Q4_K_M");
        assert_eq!(models[0].size, 4);

        let removed = remove_from_store(dir.path(), "Q4_K_M").unwrap();
        assert_eq!(removed, gguf);
        assert!(!gguf.exists());
        assert!(list_store(dir.path()).unwrap().is_empty());
    }

    /// A tenant artifact's `manifest.json`.
    fn manifest(id: &str, format: &str, extra: &str) -> String {
        format!(r#"{{"id":"{id}","tenantId":1,"format":"{format}","architecture":"qwen3","license":"mit"{extra}}}"#)
    }

    /// regression: a stored manifest must list its files, each with a 64-hex sha256 (as the
    /// shared golden fixture requires), so the tenant fixtures below list theirs.
    const GGUF_FILES: &str =
        r#","files":[{"path":"model.gguf","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":4}]"#;
    const ADAPTER_OVER_B1: &str = r#","adapterOf":"b1","files":[{"path":"adapter_config.json","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":7},{"path":"adapter_model.safetensors","sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","bytes":1}]"#;
    /// [`GGUF_FILES`] with the GGUF at `sub/model.gguf`.
    const NESTED_GGUF_FILES: &str =
        r#","files":[{"path":"sub/model.gguf","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":4}]"#;

    #[test]
    fn regression_rm_of_a_tenant_adapter_removes_the_adapter_not_its_base() {
        let dir = tempfile::tempdir().unwrap();
        let base_dir = dir.path().join("tenant").join("b1");
        let lora_dir = dir.path().join("tenant").join("l1");
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&lora_dir).unwrap();
        fs::write(base_dir.join("manifest.json"), manifest("b1", "gguf", GGUF_FILES)).unwrap();
        fs::write(base_dir.join("model.gguf"), b"GGUF").unwrap();
        fs::write(lora_dir.join("manifest.json"), manifest("l1", "lora-adapter", ADAPTER_OVER_B1)).unwrap();
        fs::write(lora_dir.join("adapter_config.json"), br#"{"r":8}"#).unwrap();
        fs::write(lora_dir.join("adapter_model.safetensors"), b"x").unwrap();
        let names: Vec<String> = list_store(dir.path()).unwrap().into_iter().map(|m| m.name).collect();
        assert_eq!(names, vec!["tenant/b1", "tenant/l1"]);

        assert_eq!(remove_from_store(dir.path(), "tenant/l1").unwrap(), lora_dir);
        assert!(!lora_dir.exists());
        assert!(base_dir.join("model.gguf").exists(), "the base stays");
        assert_eq!(remove_from_store(dir.path(), "tenant/b1").unwrap(), base_dir);
        assert!(list_store(dir.path()).unwrap().is_empty());
    }

    #[test]
    fn regression_rm_of_a_nested_tenant_gguf_removes_its_artifact_dir_not_the_files_folder() {
        let dir = tempfile::tempdir().unwrap();
        let tenant = dir.path().join("tenant");
        let art = tenant.join("n1");
        fs::create_dir_all(art.join("sub")).unwrap();
        fs::write(art.join("manifest.json"), manifest("n1", "gguf", NESTED_GGUF_FILES)).unwrap();
        fs::write(art.join("sub").join("model.gguf"), b"GGUF").unwrap();
        assert_eq!(remove_from_store(dir.path(), "tenant/n1").unwrap(), art);
        assert!(!art.exists(), "the whole artifact, manifest included");
        assert!(tenant.exists(), "never above the artifact");
    }

    #[test]
    fn regression_rm_removes_a_refused_tenant_artifact() {
        let dir = tempfile::tempdir().unwrap();
        let lora_dir = dir.path().join("tenant").join("l1");
        fs::create_dir_all(&lora_dir).unwrap();
        fs::write(lora_dir.join("manifest.json"), manifest("l1", "lora-adapter", ADAPTER_OVER_B1)).unwrap();
        fs::write(lora_dir.join("adapter_config.json"), br#"{"r":8}"#).unwrap();
        fs::write(lora_dir.join("adapter_model.safetensors"), b"x").unwrap();
        let broken = dir.path().join("tenant").join("broken");
        fs::create_dir_all(&broken).unwrap();
        fs::write(broken.join("manifest.json"), b"{not json").unwrap();
        assert!(list_store(dir.path()).unwrap().is_empty(), "neither is served");

        assert_eq!(remove_from_store(dir.path(), "tenant/l1").unwrap(), lora_dir, "base missing");
        assert!(!lora_dir.exists());
        assert_eq!(remove_from_store(dir.path(), "tenant/broken").unwrap(), broken, "manifest unreadable, by its directory");
        assert!(!broken.exists());
        assert!(dir.path().join("tenant").exists(), "never above the artifact");
    }

    #[cfg(unix)]
    #[test]
    fn regression_rm_through_a_linked_tenant_root_removes_only_that_artifact() {
        let root = tempfile::tempdir().unwrap();
        let (store, real) = (root.path().join("store"), root.path().join("tenants"));
        fs::create_dir_all(&store).unwrap();
        for id in ["x", "y"] {
            fs::create_dir_all(real.join(id)).unwrap();
            fs::write(real.join(id).join("manifest.json"), b"{not json").unwrap();
        }
        std::os::unix::fs::symlink(&real, store.join("tenant")).unwrap();
        remove_from_store(&store, "tenant/x").unwrap();
        assert!(!real.join("x").exists() && real.join("y").exists());
        assert!(store.join("tenant").symlink_metadata().unwrap().is_symlink(), "the link stays");
    }

    #[test]
    fn regression_rm_selects_a_tenant_model_only_by_its_tenant_name() {
        let dir = tempfile::tempdir().unwrap();
        let base_dir = dir.path().join("tenant").join("b1");
        fs::create_dir_all(&base_dir).unwrap();
        fs::write(base_dir.join("manifest.json"), manifest("b1", "gguf", GGUF_FILES)).unwrap();
        fs::write(base_dir.join("model.gguf"), b"GGUF").unwrap();
        // Its file's stem, name or path removed the whole artifact before.
        let full = base_dir.join("model.gguf").to_string_lossy().into_owned();
        for by_file in ["model", "model.gguf", full.as_str()] {
            assert!(remove_from_store(dir.path(), by_file).is_err(), "{by_file}");
            assert!(base_dir.join("model.gguf").exists(), "{by_file}");
        }
        assert_eq!(remove_from_store(dir.path(), "tenant/b1").unwrap(), base_dir);
    }

    #[test]
    fn regression_a_manifest_outside_tenant_is_never_removed_as_an_artifact() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("org--m").join("resolve").join("main");
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("manifest.json"), manifest("main", "gguf", GGUF_FILES)).unwrap();
        fs::write(folder.join("model.gguf"), b"GGUF").unwrap();
        fs::write(folder.join("other.gguf"), b"GGUF").unwrap();
        assert!(remove_from_store(dir.path(), "tenant/main").is_err(), "not an artifact");
        // A plain model: its one file goes, never the folder or the stray manifest.
        assert_eq!(remove_from_store(dir.path(), "model").unwrap(), folder.join("model.gguf"));
        assert!(folder.join("manifest.json").exists() && folder.join("other.gguf").exists());
    }

    #[test]
    fn rm_missing_errors() {
        let dir = tempfile::tempdir().unwrap();
        let err = remove_from_store(dir.path(), "ghost").unwrap_err();
        assert!(err.to_string().contains("not found"));
    }

    #[test]
    fn ls_shows_a_tenant_models_provenance() {
        let manifest = bfi_runtime::manifest::ArtifactManifest::from_json(
            br#"{"id":"a1","tenantId":1,"format":"gguf","architecture":"qwen3","license":"mit"}"#,
        )
        .unwrap();
        let mut m = StoreEntry { name: "tenant/a1".into(), path: PathBuf::from("m.gguf"), size: 2048, provenance: None, adapter: None };
        assert_eq!(ls_line(&m), format!("{:<32} 2.00 KiB", "tenant/a1"));
        m.provenance = Some(bfi_runtime::manifest::Provenance { manifest, dir: PathBuf::from("tenant/a1") });
        assert!(ls_line(&m).ends_with("tenant · gguf · qwen3 · mit"), "{}", ls_line(&m));
    }

    #[test]
    fn regression_bfi_ls_prints_the_one_base_missing_hint() {
        // regression: `bfi ls` spelled its own copy of the hint instead of BASE_MISSING_HINT.
        let refusal = |reason: String| StoreRefusal { path: "s/tenant/l1".into(), reason, model: Some("tenant/l1".into()) };
        let missing = refusal(bfi_runtime::LoraError::BaseMissing("tenant/b1".into()).to_string());
        let line = ls_refusal_line(&missing);
        assert!(line.contains("(adapter_base_missing: tenant/b1; "), "the coded reason leads: {line}");
        assert!(line.ends_with(&format!("; {BASE_MISSING_HINT})")), "{line}");
        let other = ls_refusal_line(&refusal("format evermind is not served by bfi".into()));
        assert!(other.ends_with("(format evermind is not served by bfi)") && !other.contains(BASE_MISSING_HINT), "{other}");
    }

    /// Linux only: there `Tenant/` is a folder of its own beside `tenant/`.
    #[cfg(target_os = "linux")]
    #[test]
    fn regression_a_tenant_lookalike_folder_is_refused_by_the_walk_resolve_and_bfi_ls_alike() {
        // regression: `<store>/Tenant/x.gguf` was listed by the walk as model `x` while a
        // request for its path was refused. `tenant` is reserved in any case, everywhere.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("Tenant").join("x.gguf");
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, b"GGUF").unwrap();
        let scan = scan_store(dir.path()).unwrap();
        assert!(scan.models.is_empty(), "never listed: {:?}", scan.models);
        assert!(scan.resolve_in_store(dir.path(), "Tenant/x.gguf").is_err(), "refused by path");
        assert!(scan.resolve_in_store(dir.path(), "x").is_err(), "and by a name the walk never listed");
        let lines: Vec<String> = scan.refused.iter().map(ls_refusal_line).collect();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].starts_with("bfi ls: not served: ") && lines[0].contains("Tenant") && lines[0].contains("reserved for tenant artifacts"), "{}", lines[0]);
    }
}
