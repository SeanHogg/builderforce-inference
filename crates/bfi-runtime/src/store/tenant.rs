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
use crate::manifest::{tally, tenant_model_name, ArtifactDir, ArtifactFile, ArtifactFormat, ArtifactManifest, Provenance, MANIFEST_FILE};

/// Store directory names a Hugging Face repo's GGUF may be pulled under: the repo itself,
/// or the conventional `-GGUF` repo beside a transformers one (compared case-insensitively).
const GGUF_REPO_SUFFIXES: &[&str] = &["", "-gguf"];

/// `plain` and `artifact_dirs` sorted by path.
pub(super) fn resolve(store: &Path, plain: Vec<InstalledModel>, artifact_dirs: Vec<PathBuf>) -> StoreScan {
    let mut refused = Vec::new();
    let (mut ggufs, mut others) = (Vec::new(), Vec::new());
    for dir in artifact_dirs {
        match ArtifactManifest::read_in(&dir) {
            Ok(m) if m.format == ArtifactFormat::Gguf => ggufs.push((dir, m)),
            Ok(m) => others.push((dir, m)),
            Err(reason) => refused.push(StoreRefusal { path: dir, reason, model: None }),
        }
    }

    // Every base an adapter may name, by the name it is looked up by.
    let mut bases = Bases { tenant: HashMap::new(), pulled: PulledRepos::of(store, &plain) };
    let mut tenant = Vec::new();
    for (dir, m) in ggufs {
        match gguf_in(&dir, &m) {
            Ok((path, size)) => {
                bases.tenant.insert(m.id.clone(), Base { path: path.clone(), size });
                let name = m.model_name();
                tenant.push(InstalledModel { name, path, size, provenance: Some(Provenance { manifest: m, dir }), adapter: None });
            }
            Err(reason) => refused.push(StoreRefusal { path: dir, reason, model: Some(m.model_name()) }),
        }
    }
    for (dir, m) in others {
        let model = Some(m.model_name());
        if !m.format.served_by_bfi() {
            let reason = format!("format {} is not served by bfi (gguf and lora-adapter are)", m.format.id());
            refused.push(StoreRefusal { path: dir, reason, model });
            continue;
        }
        match adapter_model(&dir, m, &bases) {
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
fn adapter_model(dir: &Path, m: ArtifactManifest, bases: &Bases) -> Result<InstalledModel, String> {
    let artifact = ArtifactDir::open(dir)?;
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
        let (_, size) = listed_on_disk(&artifact, file)?.ok_or_else(|| format!("lora-adapter artifact has no {name}"))?;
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
        Some(id) => bases.tenant.get(id).ok_or_else(|| missing(tenant_model_name(id)))?,
        None => {
            let repo = m.base.as_ref().and_then(|b| b.hf_repo.as_deref()).ok_or("the manifest names no base")?;
            bases.pulled.get(repo).ok_or_else(|| missing(repo.to_string()))?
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
/// or through a symlink, [`ArtifactFile::path_in`]), cannot be read, or its size is not the
/// manifest's ([`ArtifactFile::size_on_disk`]).
fn listed_on_disk(dir: &ArtifactDir, f: &ArtifactFile) -> Result<Option<(PathBuf, u64)>, String> {
    let path = dir.path_of(f)?;
    tally::fs_call();
    match std::fs::metadata(&path) {
        Ok(md) if md.is_file() => Ok(Some((path, f.checked_size(md.len())?))),
        Ok(_) => Ok(None),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", f.path)),
    }
}

/// The artifact's GGUF: the first file its manifest lists with a `.gguf` extension (any
/// case) that is on disk, at any depth inside `dir` and never outside it, at its listed size
/// ([`listed_on_disk`]). A `.gguf` the manifest does not list is never loaded. Else the
/// refusal reason.
fn gguf_in(dir: &Path, m: &ArtifactManifest) -> Result<(PathBuf, u64), String> {
    let artifact = ArtifactDir::open(dir)?;
    for f in m.files.iter().filter(|f| f.is_gguf()) {
        if let Some(found) = listed_on_disk(&artifact, f)? {
            return Ok(found);
        }
    }
    Err("gguf artifact has no listed .gguf file on disk".into())
}

/// A GGUF an adapter applies over.
pub(super) struct Base {
    path: PathBuf,
    size: u64,
}

/// The installed GGUFs an adapter's base ref may name.
struct Bases {
    /// Tenant GGUFs, by artifact id.
    tenant: HashMap<String, Base>,
    pulled: PulledRepos,
}

/// The first pulled GGUF (by path) of each store folder, found by its repo's name: one pass
/// over the store's models for all the adapters, not one for each.
pub(super) struct PulledRepos {
    /// By the folder's name in lowercase: the model's place in path order, and its file.
    by_folder: HashMap<String, (usize, Base)>,
}

impl PulledRepos {
    /// `plain` sorted by path.
    pub(super) fn of(store: &Path, plain: &[InstalledModel]) -> Self {
        let mut by_folder = HashMap::new();
        for (place, model) in plain.iter().enumerate() {
            tally::model_name();
            let top = model.path.strip_prefix(store).ok().and_then(|rel| rel.components().next());
            if let Some(top) = top.and_then(|c| c.as_os_str().to_str()) {
                let base = || (place, Base { path: model.path.clone(), size: model.size });
                by_folder.entry(top.to_ascii_lowercase()).or_insert_with(base);
            }
        }
        Self { by_folder }
    }

    /// The first pulled GGUF (by path) under the store directory of `repo` or its `-GGUF` twin.
    pub(super) fn get(&self, repo: &str) -> Option<&Base> {
        let stem = repo.replace('/', "--").to_ascii_lowercase();
        let found = GGUF_REPO_SUFFIXES.iter().filter_map(|suffix| {
            tally::model_name();
            self.by_folder.get(&format!("{stem}{suffix}"))
        });
        found.min_by_key(|(place, _)| *place).map(|(_, base)| base)
    }
}

#[cfg(test)]
mod tests;
