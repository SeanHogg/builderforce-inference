//! Local store under `~/.builderforce/models/` (or `BFI_MODELS_DIR`): resolving the model a
//! command names (its GGUF and the adapter it brings). Listing and removal are [`bfi_store`],
//! shared with `bfi serve`, and re-exported here.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
pub use bfi_runtime::format_bytes;
use bfi_runtime::{
    models_dir, options_with_adapter, scan_store, EngineOptions, LoraDir, Resolved, Unresolved,
    BASE_MISSING_HINT,
};
use serde_json::{json, Value};

pub use bfi_store::{list_store, ls_line, ls_lines, ls_refusal_line, remove_from_store, StoreEntry};

use crate::cli::EngineFlags;
use crate::commands::engine_options;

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
mod tests {
    use super::*;

    /// A tenant artifact's `manifest.json`.
    fn manifest(id: &str, format: &str, extra: &str) -> String {
        format!(r#"{{"id":"{id}","tenantId":1,"format":"{format}","architecture":"qwen3","license":"mit"{extra}}}"#)
    }

    /// regression: a stored manifest must list its files, each with a 64-hex sha256 (as the
    /// shared golden fixture requires), so the tenant fixtures below list theirs.
    const GGUF_FILES: &str =
        r#","files":[{"path":"model.gguf","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":4}]"#;
    const ADAPTER_OVER_B1: &str = r#","adapterOf":"b1","files":[{"path":"adapter_config.json","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":7},{"path":"adapter_model.safetensors","sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","bytes":1}]"#;

    #[test]
    fn regression_run_of_a_tenant_adapter_whose_base_is_missing_answers_the_base_missing_code() {
        let dir = tempfile::tempdir().unwrap();
        let lora_dir = dir.path().join("tenant").join("l1");
        std::fs::create_dir_all(&lora_dir).unwrap();
        std::fs::write(lora_dir.join("manifest.json"), manifest("l1", "lora-adapter", ADAPTER_OVER_B1)).unwrap();
        std::fs::write(lora_dir.join("adapter_config.json"), br#"{"r":8}"#).unwrap();
        std::fs::write(lora_dir.join("adapter_model.safetensors"), b"x").unwrap();
        let err = resolve_in_store(dir.path(), "tenant/l1").err().expect("refused, never its directory loaded").to_string();
        // regression: exactly the code and the base ref (a UI takes the rest as the ref).
        assert_eq!(err, "adapter_base_missing: tenant/b1");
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
    fn regression_a_tenant_models_serve_metrics_carry_its_manifest_trace() {
        let dir = tempfile::tempdir().unwrap();
        let art = dir.path().join("tenant").join("t1");
        std::fs::create_dir_all(&art).unwrap();
        let files = GGUF_FILES;
        let trace = r#","traceId":"0123456789abcdef0123456789abcdef""#;
        std::fs::write(art.join("manifest.json"), manifest("t1", "gguf", &format!("{files}{trace}"))).unwrap();
        std::fs::write(art.join("model.gguf"), b"GGUF").unwrap();
        let local = resolve_in_store(dir.path(), "tenant/t1").unwrap();
        assert_eq!(local.trace_id.as_deref(), Some("0123456789abcdef0123456789abcdef"));
        let extra = local.span_extra("tenant/t1");
        assert_eq!(extra, vec![("model", json!("tenant/t1")), ("traceId", json!("0123456789abcdef0123456789abcdef"))]);

        // A legacy manifest (no traceId) and a plain GGUF carry only the model.
        std::fs::write(art.join("manifest.json"), manifest("t1", "gguf", files)).unwrap();
        let legacy = resolve_in_store(dir.path(), "tenant/t1").unwrap();
        assert_eq!(legacy.span_extra("tenant/t1"), vec![("model", json!("tenant/t1"))]);
    }
}
