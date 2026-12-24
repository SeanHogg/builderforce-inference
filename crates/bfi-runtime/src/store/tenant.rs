//! Tenant artifacts in the store: a directory with a `manifest.json` is one artifact.
//!
//! - `gguf` → a model named `tenant/<artifactId>` (its `.gguf` file).
//! - `lora-adapter` → a model named `tenant/<artifactId>` that loads its BASE plus the
//!   adapter. The base is the artifact `adapterOf` (else `base.artifactId`) names, or the
//!   pulled GGUF of `base.hfRepo` (that repo, or its `-GGUF` twin, under the store).
//! - any other format → refused with the reason (bfi does not serve it).
//!
//! Every file served is one the manifest lists, inside the artifact directory (never through
//! a symlink out of it), and of the size the manifest says: a cheap check, never a hash
//! (`bfi verify` hashes).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use bfi_models::lora::{ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE};
use bfi_models::LoraError;

use super::{InstalledModel, StoreRefusal, StoreScan};
use crate::engine::LoraDir;
use crate::manifest::{tenant_model_name, ArtifactFile, ArtifactFormat, ArtifactManifest, Provenance, MANIFEST_FILE};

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

/// A `lora-adapter` artifact as a servable model over its installed base. Its two files
/// (`adapter_config.json`, `adapter_model.safetensors`) must be listed in the manifest in
/// one directory, and be on disk inside it with their listed sizes ([`listed_on_disk`]):
/// the engine reads exactly those two paths of the directory.
fn adapter_model(
    store: &Path,
    dir: &Path,
    m: ArtifactManifest,
    plain: &[InstalledModel],
    tenant_ggufs: &HashMap<String, InstalledModel>,
) -> Result<InstalledModel, String> {
    let mut weights = 0;
    let mut folder = None;
    for name in [ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE] {
        let mut matches = m.files.iter().filter(|f| f.path.rsplit('/').next() == Some(name));
        let file = matches.next().ok_or_else(|| format!("lora-adapter artifact does not list {name} in its {MANIFEST_FILE}"))?;
        let parent = Path::new(&file.path).parent().unwrap_or(Path::new(""));
        if matches.next().is_some() || folder.is_some_and(|first| first != parent) {
            return Err(format!("lora-adapter artifact does not list a unique {name} beside its other members"));
        }
        folder = Some(parent);
        let (_, size) = listed_on_disk(dir, file)?.ok_or_else(|| format!("lora-adapter artifact has no {name}"))?;
        if name == ADAPTER_WEIGHTS_FILE {
            weights = size;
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
    Ok(InstalledModel {
        name: m.model_name(),
        path: base.path.clone(),
        size: base.size + weights,
        adapter: Some(LoraDir { dir: dir.join(folder.unwrap_or(Path::new(""))), architecture: Some(m.architecture.clone()) }),
        provenance: Some(Provenance { manifest: m, dir: dir.to_path_buf() }),
    })
}

/// The listed file `f` on disk inside the artifact directory `dir`: its resolved path and
/// size, `None` when it is not on disk. Refused when it resolves outside `dir` (by its path
/// or through a symlink, [`ArtifactFile::path_in`]) or its size is not the manifest's
/// ([`ArtifactFile::size_on_disk`]).
fn listed_on_disk(dir: &Path, f: &ArtifactFile) -> Result<Option<(PathBuf, u64)>, String> {
    let path = f.path_in(dir)?;
    if !path.is_file() {
        return Ok(None);
    }
    let size = f.size_on_disk(&path)?;
    Ok(Some((path, size)))
}

/// The artifact's GGUF: the first file its manifest lists with a `.gguf` extension (any
/// case) that is on disk, at any depth inside `dir` and never outside it, at its listed size
/// ([`listed_on_disk`]). A `.gguf` the manifest does not list is never loaded. Else the
/// refusal reason.
fn gguf_in(dir: &Path, m: &ArtifactManifest) -> Result<(PathBuf, u64), String> {
    for f in m.files.iter().filter(|f| f.is_gguf()) {
        if let Some(found) = listed_on_disk(dir, f)? {
            return Ok(found);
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
mod tests;
