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
use crate::manifest::{is_tenant_dir_name, tally, tenant_artifact_id, Provenance, MANIFEST_FILE, TENANT_DIR};

mod parts;
mod pulled;
mod resolve;
mod root;
mod tenant;
mod walk;

pub use pulled::{match_quant_file, models_led_to, named_model, names_quant};
pub use resolve::{Resolved, Unresolved};

/// The ONE human hint for a tenant adapter whose base is not installed, printed after the
/// model's name by `bfi run|bench` and the `bfi serve` log (never in the coded
/// `adapter_base_missing: <base ref>` message a host reads).
pub const BASE_MISSING_HINT: &str = "its base is not installed (install the base artifact, or bfi pull a GGUF of it)";

/// The model store directory: `~/.builderforce/models/`.
pub fn models_dir() -> PathBuf {
    bf_home::env_or_home("BFI_MODELS_DIR", "models")
}

/// Path to a model by name or alias: an existing local path first (the CLI's explicit
/// `bfi run ./model.gguf`), then [`store_path`] in [`models_dir`].
pub fn model_path(name: &str) -> PathBuf {
    local_or(name, || store_path(name, &models_dir()))
}

/// [`model_path`] with the aliases already read ([`reported_aliases`]), for a caller that
/// needs both: an alias file that cannot be read is reported once, not by each.
pub fn model_path_with(name: &str, aliases: &AliasMap) -> PathBuf {
    local_or(name, || store_path_with(name, &models_dir(), |name| aliases.get(name).cloned()))
}

fn local_or(name: &str, in_store: impl FnOnce() -> PathBuf) -> PathBuf {
    let p = PathBuf::from(name);
    if p.exists() { p } else { in_store() }
}

/// Where `name` sits in the store `store`, never read as a local path: the name in the
/// store, else its alias, else a Hugging Face repo's pulled layout, else the name in the
/// store (where it would be). What a server request name resolves through; the caller
/// still holds the result to the store ([`StoreScan::resolve_in_store`]).
pub(crate) fn store_path(name: &str, store: &Path) -> PathBuf {
    store_path_with(name, store, |name| reported_aliases_in(store).remove(name))
}

/// The files whose coming, going or change may lead `name` elsewhere in the store `store`
/// ([`store_path`]): the file of that very name, the alias file, and what its alias names
/// (which counts only once it is there). For a host that keeps what a name led to: `stamp`
/// is given each BEFORE it is read here, so a change in between shows in its stamp.
pub fn name_lookups<T>(name: &str, store: &Path, mut stamp: impl FnMut(PathBuf) -> T) -> Vec<T> {
    let mut stamps = vec![stamp(store.join(name)), stamp(store.join(ALIASES_FILE))];
    // Nothing to report here: the resolution of the name reads the same file, and does.
    let alias = aliases_for_resolve(store, |_| {}).remove(name);
    stamps.extend(alias.map(|target| stamp(store.join(target))));
    stamps
}

/// [`store_path`] with the alias of a name the store does not hold looked up by `alias`.
fn store_path_with(name: &str, store: &Path, alias: impl FnOnce(&str) -> Option<String>) -> PathBuf {
    let in_store = store.join(name);
    tally::fs_call();
    if in_store.exists() {
        return in_store;
    }

    // Try resolving alias
    if let Some(resolved) = alias(name) {
        let resolved_path = store.join(resolved);
        tally::fs_call();
        if resolved_path.exists() {
            return resolved_path;
        }
    }

    // Fall back: assume it's a HuggingFace repo
    // Format: "org/model:quant" -> "org--model/resolve/main/gguf/quant.gguf"
    if name.contains('/') && !name.contains("--") {
        let parts: Vec<&str> = name.split(':').collect();
        let repo = parts[0];
        let quant = parts.get(1).unwrap_or(&"gguf");
        let model_dir = repo.replace('/', "--");
        return store.join(&model_dir).join("resolve").join("main").join(format!("{}.gguf", quant));
    }

    in_store
}

/// An installed model entry.
#[derive(Debug, Clone, PartialEq)]
pub struct InstalledModel {
    /// Model name: the file stem ([`bfi_gguf::model_name`]), or `tenant/<artifactId>` for a
    /// tenant artifact.
    pub name: String,
    /// Full path to the GGUF file, the first of a model in several
    /// ([`bfi_gguf::model_files`]); an adapter's base GGUF for a `lora-adapter` artifact.
    pub path: PathBuf,
    /// Size in bytes of all its files (the base plus the adapter weights for an adapter).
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
    ///
    /// Only a tenant name has one: a store `.gguf` link the walk refused carries its plain
    /// name (a file stem, never `tenant/…`), so it is reported by `bfi ls` but never found here.
    pub fn refusal_of(&self, name: &str) -> Option<&StoreRefusal> {
        let dir = tenant_artifact_id(name)?;
        let artifacts = || self.refused.iter().filter(|r| is_tenant_artifact_dir(&r.path));
        artifacts()
            .find(|r| r.model.as_deref() == Some(name))
            .or_else(|| artifacts().find(|r| r.model.is_none() && r.path.file_name().and_then(|f| f.to_str()) == Some(dir)))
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

/// Whether `path` is a `tenant/<id>` directory: its parent is the store's `tenant`
/// ([`is_tenant_dir_name`], the one tenant-folder rule).
fn is_tenant_artifact_dir(path: &Path) -> bool {
    path.parent().and_then(Path::file_name).and_then(|f| f.to_str()).is_some_and(is_tenant_dir_name)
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
    let walk::Walked { models: mut plain, refused: links } = walk::plain_models(dir)?;
    let mut artifacts = tenant_artifact_dirs(&dir.join(TENANT_DIR))?;
    plain.sort_by(|a, b| a.path.cmp(&b.path));
    artifacts.sort();
    let mut scan = tenant::resolve(dir, plain, artifacts);
    // A `.gguf` link the walk would not list is reported with the store's other refusals.
    // It carries its plain name (`model`), so it is never taken for a tenant artifact's.
    scan.refused.extend(links);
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
    tally::fs_call();
    for entry in std::fs::read_dir(tenant).with_context(|| format!("read {}", tenant.display()))? {
        let path = entry?.path();
        tally::fs_call();
        if path.join(MANIFEST_FILE).is_file() {
            dirs.push(path);
        }
    }
    Ok(dirs)
}

/// Alias mapping: user alias -> HF path.
pub type AliasMap = std::collections::HashMap<String, String>;

/// Load aliases.toml from the model store ([`models_dir`]).
/// Returns an empty map if the file doesn't exist.
pub fn aliases() -> Result<AliasMap> {
    aliases_in(&models_dir())
}

/// The aliases of the model store ([`models_dir`]) for a command that goes on without them:
/// a file that cannot be read is reported on stderr, by the rule every resolution follows
/// ([`aliases_for_resolve`]), and reads as no aliases.
pub fn reported_aliases() -> AliasMap {
    reported_aliases_in(&models_dir())
}

/// [`reported_aliases`] of the model store `store`.
pub fn reported_aliases_in(store: &Path) -> AliasMap {
    aliases_for_resolve(store, |line| eprintln!("{line}"))
}

/// The alias file's name in the store.
const ALIASES_FILE: &str = "aliases.toml";

/// The store's aliases for resolving a name ([`store_path`]): one `aliases.toml` that cannot
/// be read is reported (`report`, one line) and resolution goes on without aliases, never
/// silently.
fn aliases_for_resolve(store: &Path, report: impl FnOnce(String)) -> AliasMap {
    aliases_in(store).unwrap_or_else(|e| {
        report(format!("bfi: aliases not read ({e:#}); resolving without aliases"));
        AliasMap::new()
    })
}

/// Load `aliases.toml` from the store `store`; an empty map if the file doesn't exist.
fn aliases_in(store: &Path) -> Result<AliasMap> {
    let path = store.join(ALIASES_FILE);
    tally::fs_call();
    let content = match std::fs::read_to_string(&path) {
        Ok(content) => content,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(AliasMap::new()),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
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
mod growth_tests;
#[cfg(test)]
mod linked_tenant_tests;
#[cfg(test)]
mod tests;
