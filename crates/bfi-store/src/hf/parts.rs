//! Pulling a model, in one file or in several parts. The store takes a model for whole when
//! every part has its name, so the parts are named only once all of them are downloaded and
//! checked, and the first one last: a pull that fails or is stopped never leaves a model that
//! looks whole and is not.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use bfi_gguf::PartName;
use bfi_runtime::names_quant;

use super::download::{create_folder_of, download_resumable_cancelling, fetched, is_present, lock, partial_path, rename};
use super::space::check_room;
use super::watch::{Progress, Run, Watched};
use super::{dest_path, Cancel, ModelSpec, RemoteFile};
use crate::StoreError;

/// Every file of the model whose picked file is `picked`, the first one first. One the repo
/// `repo` does not have is an error.
pub(super) fn all_files(picked: &str, files: Vec<RemoteFile>, repo: &str) -> Result<Vec<RemoteFile>> {
    let names = PartName::parse(picked).map_or_else(|| vec![picked.to_string()], |name| name.names());
    let mut by_path: HashMap<String, RemoteFile> = files.into_iter().map(|f| (f.path.clone(), f)).collect();
    let file = |name: String| by_path.remove(&name).ok_or_else(|| StoreError::Upstream(format!("{repo} has no {name}, which the model needs")));
    Ok(names.into_iter().map(file).collect::<Result<_, StoreError>>()?)
}

/// Download `files`, all those of one model ([`super::resolve_remote`]), into the store
/// `models_dir`. The path the model is opened by.
pub fn pull_into(models_dir: &Path, spec: &ModelSpec, files: &[RemoteFile]) -> Result<PathBuf> {
    pull_into_watching(models_dir, spec, files, &Cancel::new(), |_| {})
}

/// The pull itself: `watch` is told of every step ([`Progress`]), and it stops when `cancel`
/// says: before a file's work, on every read of a body, between one file and the next, and
/// before any part is given its name — a cancel that lands as the last byte arrives still
/// publishes nothing. What the pull downloaded by then stays as the partials the next pull
/// resumes. One the disk has no room for downloads nothing ([`StoreError::NoRoom`]).
pub fn pull_into_watching(models_dir: &Path, spec: &ModelSpec, files: &[RemoteFile], cancel: &Cancel, watch: impl FnMut(Progress<'_>)) -> Result<PathBuf> {
    let pull = Watched::new(cancel, watch);
    let placed = files.iter().map(|file| place_of(file, spec).map(|place| (file, dest_path(models_dir, spec, place))));
    match placed.collect::<Result<Vec<_>>>()?.as_slice() {
        [] => Err(anyhow!("no file to pull for {}", spec.repo)),
        [(file, dest)] => {
            let done = download_resumable_cancelling(file, dest, &pull.run(file))?;
            pull.confirmed(file);
            Ok(done)
        }
        [first, others @ ..] => download_parts(first, others, cancel, &pull),
    }
}

/// The path of `file` in the store's folder of its repo: its name alone, unless only its folder
/// in the repo says the quant asked for. Then it keeps that folder, so it is found by the quant,
/// and `Q4/model.gguf` and `Q8/model.gguf` are two models.
fn place_of(file: &RemoteFile, spec: &ModelSpec) -> Result<PathBuf> {
    let path = file.path.as_str();
    let name = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("model.gguf");
    if !spec.quant.as_deref().is_some_and(|quant| !names_quant(name, quant) && names_quant(path, quant)) {
        return Ok(name.into());
    }
    let is_plain = |part: &str| !matches!(part, "" | "." | "..") && !part.contains(['\\', ':']);
    if !path.split('/').all(is_plain) {
        bail!(StoreError::Upstream(format!("the Hub lists {path:?}, which cannot be a path in the store")));
    }
    Ok(path.split('/').collect())
}

/// A file to pull, and where it goes.
type Placed<'a> = (&'a RemoteFile, PathBuf);

fn download_parts(first: &Placed, others: &[Placed], cancel: &Cancel, pull: &Watched<impl FnMut(Progress<'_>)>) -> Result<PathBuf> {
    let (first_file, first_dest) = first;
    create_folder_of(first_dest)?;
    // The lock of the first part is the model's.
    let _running = lock(first_dest)?;
    cancel.check()?;

    let has_first = is_present(first_file, first_dest)?;
    if has_first {
        pull.confirmed(first_file);
    }
    let mut wanted: Vec<(&RemoteFile, &Path)> = Vec::new();
    for (file, dest) in others {
        if is_present(file, dest)? {
            pull.confirmed(file);
        } else {
            wanted.push((*file, dest.as_path()));
        }
    }
    if has_first && wanted.is_empty() {
        eprintln!("already present {}", first_dest.display());
        return Ok(first_dest.clone());
    }
    let first_wanted = (!has_first).then_some((*first_file, first_dest.as_path()));
    check_room(&first_wanted.into_iter().chain(wanted.iter().copied()).collect::<Vec<_>>())?;

    // Until here an older model of these names stays whole. Each part waits, checked, under
    // its partial's name, from which the next pull goes on should this one stop.
    let mut ready = Vec::new();
    if !has_first {
        fetched(first_file, first_dest, &pull.run(first_file))?.checked(first_dest, first_file.sha256.as_deref())?;
        pull.confirmed(first_file);
    }
    for (file, dest) in wanted {
        cancel.check()?;
        let checked = fetched(file, dest, &pull.run(file))?.checked(dest, file.sha256.as_deref())?;
        pull.confirmed(file);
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
