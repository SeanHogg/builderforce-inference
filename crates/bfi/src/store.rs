//! Local store under `~/.builderforce/models/` (or `BFI_MODELS_DIR`): listing, removal,
//! and resolving the model a command names (its GGUF and the adapter it brings).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use bfi_runtime::{
    models_dir, options_with_adapter, scan_store, EngineOptions, LoraDir, Resolved, StoreRefusal, Unresolved,
    BASE_MISSING_HINT,
};
use serde_json::{json, Value};

use crate::cli::EngineFlags;
use crate::commands::engine_options;

mod named;
pub(crate) use named::ls_lines;
use named::Named;

/// One installed model: the runtime's store entry (one store walk for `bfi ls`, `bfi rm`,
/// model resolution and `GET /v1/models`).
pub type StoreEntry = bfi_runtime::InstalledModel;

/// Every model under `dir` (pulled GGUFs and tenant artifacts). Missing dir → empty list.
pub fn list_store(dir: &Path) -> Result<Vec<StoreEntry>> {
    bfi_runtime::list_models_in(dir)
}

/// Delete a model by its name, or the stem, name or path of any of its files. A model in
/// several parts is removed whole, and one with a part missing as what is left of it. When
/// more than one model has the name, none is removed: the error lists a path for each, and a
/// path is always one model's.
///
/// A tenant artifact is removed as its whole directory — the one its provenance records (never
/// the folder its GGUF happens to sit in), served or refused; for an adapter that is the
/// adapter, never its base. It is selected only by its `tenant/<id>` name, never by a file.
pub fn remove_from_store(dir: &Path, name: &str) -> Result<PathBuf> {
    let scan = scan_store(dir)?;
    if let Some(artifact) = scan.artifact_dir(name) {
        fs::remove_dir_all(artifact).with_context(|| format!("remove {}", artifact.display()))?;
        return Ok(artifact.to_path_buf());
    }
    let mut found: Vec<Named> = Named::all(&scan).into_iter().filter(|model| model.answers_to(name)).collect();
    if let Some(place) = found.iter().position(|model| model.is_at(name)) {
        return remove_files(&found.swap_remove(place).files);
    }
    match found.as_slice() {
        [] => bail!("model not found in store: {name}"),
        [model] => remove_files(&model.files),
        several => {
            let first = several.iter().filter_map(|model| model.files.first());
            let paths: String = first.map(|file| format!("\n  {}", file.display())).collect();
            bail!("{} models in the store are named {name}, and none is removed; bfi rm the path of one:{paths}", several.len())
        }
    }
}

/// Remove `files`, in their order: the first of them. The first part goes first, so a removal
/// that stops leaves a model that is not whole, and is listed as that.
fn remove_files(files: &[PathBuf]) -> Result<PathBuf> {
    for file in files {
        fs::remove_file(file).with_context(|| format!("remove {}", file.display()))?;
    }
    files.first().cloned().context("the model's files are gone")
}

pub fn format_bytes(n: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let x = n as f64;
    if x >= GIB {
        format!("{:.2} GiB", x / GIB)
    } else if x >= MIB {
        format!("{:.2} MiB", x / MIB)
    } else if x >= KIB {
        format!("{:.2} KiB", x / KIB)
    } else {
        format!("{n} B")
    }
}

/// One `bfi ls` row: name and size, plus a tenant artifact's provenance.
pub(crate) fn ls_line(m: &StoreEntry) -> String {
    let row = format!("{:<32} {}", m.name, format_bytes(m.size));
    match &m.provenance {
        Some(p) => format!("{row:<46} tenant · {}", p.summary()),
        None => row,
    }
}

/// One `bfi ls` line (stderr) for what the store does not serve, with the reason. An adapter
/// whose base is missing keeps its coded reason (`adapter_base_missing: <base ref>`) and
/// adds the one human hint ([`BASE_MISSING_HINT`]).
pub(crate) fn ls_refusal_line(r: &StoreRefusal) -> String {
    let hint = if r.adapter_refusal().is_some() { format!("; {BASE_MISSING_HINT}") } else { String::new() };
    format!("bfi ls: not served: {} ({}{hint})", r.path.display(), r.reason)
}

/// A model to load: its GGUF, and the adapter a tenant `lora-adapter` artifact brings.
pub(crate) struct LocalModel {
    pub path: PathBuf,
    pub adapter: Option<LoraDir>,
    /// A tenant artifact's journey trace (its manifest's `traceId`), carried by its serve span.
    pub trace_id: Option<String>,
}

impl LocalModel {
    /// The keys every `--metrics-json` serve object of this model carries besides its timing:
    /// `model`, and the artifact's `traceId` when its manifest has one, so the span joins the
    /// artifact's journey (own-model spec §4a).
    pub(crate) fn span_extra(&self, model: &str) -> Vec<(&'static str, Value)> {
        let mut extra = vec![("model", json!(model))];
        if let Some(trace) = &self.trace_id {
            extra.push(("traceId", json!(trace)));
        }
        extra
    }

    /// The engine options for `flags`, by the one adapter rule
    /// ([`bfi_runtime::options_with_adapter`]): an explicit `--adapter` wins over the store's.
    pub(crate) fn options(&self, flags: &EngineFlags) -> EngineOptions {
        options_with_adapter(&engine_options(flags), self.adapter.as_ref())
    }
}

pub(crate) fn resolve_local_model(model: &str) -> Result<LocalModel> {
    resolve_in_store(&models_dir(), model)
}

/// [`resolve_local_model`] in the store at `dir`, by the one resolution
/// ([`bfi_runtime::StoreScan::resolve`]). A refused tenant model is its refusal: an adapter
/// whose base is missing leads with its code (`adapter_base_missing: <base ref>`, as
/// `bfi serve` answers it), with the hint on stderr.
fn resolve_in_store(dir: &Path, model: &str) -> Result<LocalModel> {
    match scan_store(dir)?.resolve(model) {
        Ok(Resolved { path, adapter, trace_id, via: _ }) => Ok(LocalModel { path, adapter, trace_id }),
        Err(Unresolved::Refused(refusal)) => Err(match refusal.adapter_refusal() {
            Some(e) => {
                eprintln!("bfi: {model}: {BASE_MISSING_HINT}");
                anyhow!(e)
            }
            None => anyhow!("{model} is not served: {}", refusal.reason),
        }),
        Err(Unresolved::NotFound(_)) => Err(anyhow!("model not found: {model} (try `bfi pull` or `bfi ls`)")),
    }
}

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
    fn regression_run_of_a_tenant_adapter_whose_base_is_missing_answers_the_base_missing_code() {
        let dir = tempfile::tempdir().unwrap();
        let lora_dir = dir.path().join("tenant").join("l1");
        fs::create_dir_all(&lora_dir).unwrap();
        fs::write(lora_dir.join("manifest.json"), manifest("l1", "lora-adapter", ADAPTER_OVER_B1)).unwrap();
        fs::write(lora_dir.join("adapter_config.json"), br#"{"r":8}"#).unwrap();
        fs::write(lora_dir.join("adapter_model.safetensors"), b"x").unwrap();
        let err = resolve_in_store(dir.path(), "tenant/l1").err().expect("refused, never its directory loaded").to_string();
        // regression: exactly the code and the base ref (a UI takes the rest as the ref).
        assert_eq!(err, "adapter_base_missing: tenant/b1");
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
    fn the_adapter_flag_loads_an_adapter_and_replaces_a_tenant_one() {
        let flags = EngineFlags { adapter: Some(PathBuf::from("my-lora")), ..EngineFlags::default() };
        assert_eq!(engine_options(&flags).lora_adapter, Some(LoraDir::new("my-lora")));
        assert_eq!(engine_options(&EngineFlags::default()).lora_adapter, None, "no adapter unless asked");
        let tenant = LocalModel { path: PathBuf::from("base.gguf"), adapter: Some(LoraDir::new("tenant/l1")), trace_id: None };
        assert_eq!(tenant.options(&EngineFlags::default()).lora_adapter, Some(LoraDir::new("tenant/l1")));
        assert_eq!(tenant.options(&flags).lora_adapter, Some(LoraDir::new("my-lora")), "the flag wins");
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
    fn regression_a_tenant_models_serve_metrics_carry_its_manifest_trace() {
        let dir = tempfile::tempdir().unwrap();
        let art = dir.path().join("tenant").join("t1");
        fs::create_dir_all(&art).unwrap();
        let files = GGUF_FILES;
        let trace = r#","traceId":"0123456789abcdef0123456789abcdef""#;
        fs::write(art.join("manifest.json"), manifest("t1", "gguf", &format!("{files}{trace}"))).unwrap();
        fs::write(art.join("model.gguf"), b"GGUF").unwrap();
        let local = resolve_in_store(dir.path(), "tenant/t1").unwrap();
        assert_eq!(local.trace_id.as_deref(), Some("0123456789abcdef0123456789abcdef"));
        let extra = local.span_extra("tenant/t1");
        assert_eq!(extra, vec![("model", json!("tenant/t1")), ("traceId", json!("0123456789abcdef0123456789abcdef"))]);

        // A legacy manifest (no traceId) and a plain GGUF carry only the model.
        fs::write(art.join("manifest.json"), manifest("t1", "gguf", files)).unwrap();
        let legacy = resolve_in_store(dir.path(), "tenant/t1").unwrap();
        assert_eq!(legacy.span_extra("tenant/t1"), vec![("model", json!("tenant/t1"))]);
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
