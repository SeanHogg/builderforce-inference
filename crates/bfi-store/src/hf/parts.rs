//! Pulling a model, in one file or in several parts. The store takes a model for whole when
//! every part has its name, so the parts are named only once all of them are downloaded and
//! checked, and the first one last: a pull that fails or is stopped never leaves a model that
//! looks whole and is not.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use bfi_gguf::PartName;

use super::download::{create_folder_of, download_resumable_cancelling, fetched, is_present, lock, partial_path, rename};
use super::{dest_path, Cancel, ModelSpec, RemoteFile};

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
    pull_into_reporting(models_dir, spec, files, |_| {})
}

/// [`pull_into`], reporting each file to `on_file` as it is confirmed: one already in the
/// store as it is checked, one downloaded as it is hashed, each exactly once, before
/// publication. A pull that fails reports nothing of the files left.
pub fn pull_into_reporting(models_dir: &Path, spec: &ModelSpec, files: &[RemoteFile], on_file: impl FnMut(&RemoteFile)) -> Result<PathBuf> {
    pull_into_cancelling(models_dir, spec, files, &Cancel::new(), on_file)
}

/// [`pull_into_reporting`] that stops when `cancel` says: before a file's work, on every
/// read of a body, between one file and the next, and before any part is given its name —
/// a cancel that lands as the last byte arrives still publishes nothing. What the pull
/// downloaded by then stays as the partials the next pull resumes.
pub fn pull_into_cancelling(models_dir: &Path, spec: &ModelSpec, files: &[RemoteFile], cancel: &Cancel, mut on_file: impl FnMut(&RemoteFile)) -> Result<PathBuf> {
    let placed = files.iter().map(|file| {
        let name = Path::new(&file.path).file_name().and_then(|s| s.to_str()).unwrap_or("model.gguf");
        (file, dest_path(models_dir, spec, name))
    });
    match placed.collect::<Vec<_>>().as_slice() {
        [] => Err(anyhow!("no file to pull for {}", spec.repo)),
        [(file, dest)] => {
            let done = download_resumable_cancelling(file, dest, cancel)?;
            on_file(file);
            Ok(done)
        }
        [first, others @ ..] => download_parts(first, others, &mut on_file, cancel),
    }
}

/// A file to pull, and where it goes.
type Placed<'a> = (&'a RemoteFile, PathBuf);

fn download_parts(first: &Placed, others: &[Placed], on_file: &mut impl FnMut(&RemoteFile), cancel: &Cancel) -> Result<PathBuf> {
    let (first_file, first_dest) = first;
    create_folder_of(first_dest)?;
    // The lock of the first part is the model's.
    let _running = lock(first_dest)?;
    cancel.check()?;

    let has_first = is_present(first_file, first_dest)?;
    if has_first {
        on_file(first_file);
    }
    let mut wanted = Vec::new();
    for (file, dest) in others {
        if is_present(file, dest)? {
            on_file(file);
        } else {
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
        fetched(first_file, first_dest, cancel)?.checked(first_dest, first_file.sha256.as_deref())?;
        on_file(first_file);
    }
    for (file, dest) in wanted {
        cancel.check()?;
        let checked = fetched(file, dest, cancel)?.checked(dest, file.sha256.as_deref())?;
        on_file(file);
        ready.push((checked, dest));
    }
    // A cancel from the last file's report, or one that landed as the bytes ended: nothing
    // is renamed, the checked partials stay for the next pull.
    cancel.check()?;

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
