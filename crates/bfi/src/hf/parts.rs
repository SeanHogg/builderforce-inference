//! Pulling a model, in one file or in several parts. The store takes a model for whole when
//! every part has its name, so the parts are named only once all of them are downloaded and
//! checked, and the first one last: a pull that fails or is stopped never leaves a model that
//! looks whole and is not.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use bfi_gguf::PartName;

use super::download::{create_folder_of, download_resumable, fetched, is_present, lock, partial_path, rename};
use super::{dest_path, ModelSpec, RemoteFile};

/// Every file of the model whose picked file is `picked`, the first one first. One the repo
/// `repo` does not have is an error.
pub(super) fn all_files(picked: &str, files: Vec<RemoteFile>, repo: &str) -> Result<Vec<RemoteFile>> {
    let names = PartName::parse(picked).map_or_else(|| vec![picked.to_string()], |name| name.names());
    let mut by_path: HashMap<String, RemoteFile> = files.into_iter().map(|f| (f.path.clone(), f)).collect();
    let file = |name: String| by_path.remove(&name).ok_or_else(|| anyhow!("{repo} has no {name}, which the model needs"));
    names.into_iter().map(file).collect()
}

/// Download `files`, all those of one model ([`super::resolve_remote`]), into the store
/// `models_dir`. The path the model is opened by.
pub fn pull_into(models_dir: &Path, spec: &ModelSpec, files: &[RemoteFile]) -> Result<PathBuf> {
    let placed = files.iter().map(|file| {
        let name = Path::new(&file.path).file_name().and_then(|s| s.to_str()).unwrap_or("model.gguf");
        (file, dest_path(models_dir, spec, name))
    });
    match placed.collect::<Vec<_>>().as_slice() {
        [] => Err(anyhow!("no file to pull for {}", spec.repo)),
        [(file, dest)] => download_resumable(file, dest),
        [first, others @ ..] => download_parts(first, others),
    }
}

/// A file to pull, and where it goes.
type Placed<'a> = (&'a RemoteFile, PathBuf);

fn download_parts(first: &Placed, others: &[Placed]) -> Result<PathBuf> {
    let (first_file, first_dest) = first;
    create_folder_of(first_dest)?;
    // The lock of the first part is the model's.
    let _running = lock(first_dest)?;

    let has_first = is_present(first_file, first_dest)?;
    let mut wanted = Vec::new();
    for (file, dest) in others {
        if !is_present(file, dest)? {
            wanted.push((file, dest));
        }
    }
    if has_first && wanted.is_empty() {
        eprintln!("already present {}", first_dest.display());
        return Ok(first_dest.clone());
    }

    // Until here an older model of these names stays whole. Each part waits, checked, under
    // its partial's name, from which the next pull goes on should this one stop.
    let mut ready = Vec::new();
    if !has_first {
        fetched(first_file, first_dest)?.checked(first_dest, first_file.sha256.as_deref())?;
    }
    for (file, dest) in wanted {
        ready.push((fetched(file, dest)?.checked(dest, file.sha256.as_deref())?, dest));
    }

    let first_ready = partial_path(first_file, first_dest);
    if has_first {
        rename(first_dest, &first_ready)?;
    } else if first_dest.exists() {
        fs::remove_file(first_dest).with_context(|| format!("remove the older {}", first_dest.display()))?;
    }
    for (partial, dest) in ready {
        rename(&partial, dest)?;
    }
    rename(&first_ready, first_dest)?;
    Ok(first_dest.clone())
}

#[cfg(test)]
mod tests;
