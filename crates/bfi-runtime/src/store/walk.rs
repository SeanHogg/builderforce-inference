//! The walk over a store's plain models: every `.gguf` file outside the store's `tenant/`
//! folder (tenant artifacts are read only through their manifest, by
//! [`super::tenant_artifact_dirs`]).

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use super::root::StoreRoot;
use super::{parts, InstalledModel, StoreRefusal};
use crate::manifest::{is_tenant_dir_name, tally, TENANT_DIR};

/// Why a symlinked folder in the store is reported, never walked.
pub(super) const SYMLINKED_FOLDER: &str = "symlinked folder is not walked; link the .gguf files instead";
/// Why a root folder named like `tenant/` in another letter case (or with trailing dots or
/// spaces) that is not the store's own `tenant/` is reported, never walked.
pub(super) const RESERVED_FOLDER: &str = "folder name is reserved for tenant artifacts; it is not walked (rename it)";

/// What the walk found: the plain models, and every entry it would not list (a `.gguf`
/// link, a symlinked folder, an entry it could not read), with the reason, so nothing is
/// dropped silently.
#[derive(Debug, Default)]
pub(super) struct Walked {
    pub models: Vec<InstalledModel>,
    pub refused: Vec<StoreRefusal>,
}

/// Plain `.gguf` models (the extension in any case) under `store`.
///
/// - `tenant` is reserved in any letter case: a root folder whose name passes
///   [`is_tenant_dir_name`] is never descended. The store's own `<store>/tenant`
///   ([`bf_home::same_file`]) is skipped silently (its artifacts are read through their
///   manifests); any other (a separate `Tenant/` where the filesystem tells it from
///   `tenant`, as on Linux) is refused, never listed, so the walk and a request name
///   ([`StoreRoot::is_tenants`]) agree on every filesystem.
/// - `<store>/tenant` may be a link (the artifacts moved to another drive). It is the store's
///   own all the same, and the folder it leads to is skipped too when it lies in the store.
/// - Any other symlinked folder is never descended (no loop, no way round the `tenant/` skip):
///   it is reported ([`SYMLINKED_FOLDER`]), so `bfi ls` names it.
/// - A symlinked `.gguf` (an import that fell back to a symlink, e.g. `bfi import ollama`)
///   is followed: listed when it resolves to a file, refused when it is dangling, resolves
///   to a folder, or resolves under the store's tenant folder ([`StoreRoot::is_tenants`]).
/// - The parts of a model in several files are one model, refused while one is missing
///   ([`parts::joined`]).
/// - An entry removed while the walk runs (`NotFound`) is skipped; any other failure to
///   read one is reported, and the walk goes on ([`readable`]).
pub(super) fn plain_models(store: &Path) -> Result<Walked> {
    let root = StoreRoot::of(store)?;
    let mut walk = Walk { own_link: store.join(TENANT_DIR), tenant_in: root.tenant_in(store), root, found: Walked::default() };
    let entries = std::fs::read_dir(store).with_context(|| format!("read {}", store.display()))?;
    walk.entries(store, entries, true)?;
    Ok(parts::joined(walk.found))
}

struct Walk {
    root: StoreRoot,
    /// `<store>/tenant`, any link there not followed.
    own_link: PathBuf,
    /// [`StoreRoot::tenant_in`] the store walked.
    tenant_in: Option<PathBuf>,
    found: Walked,
}

impl Walk {
    fn entries(&mut self, dir: &Path, entries: std::fs::ReadDir, at_root: bool) -> Result<()> {
        tally::fs_call();
        for entry in entries {
            let entry = entry.with_context(|| format!("read {}", dir.display()))?;
            let path = entry.path();
            let Some(kind) = readable(entry.file_type(), &path, &mut self.found.refused) else { continue };
            if kind.is_symlink() {
                self.symlink(path, at_root)?;
            } else if kind.is_dir() {
                if at_root && is_tenant_named(&path) {
                    self.tenant_area(path, bf_home::same_file)?;
                } else if self.tenant_in.as_ref() == Some(&path) {
                    // What a linked `tenant` leads to: read through its manifests only.
                } else if let Some(sub) = readable(std::fs::read_dir(&path), &path, &mut self.found.refused) {
                    self.entries(&path, sub, false)?;
                }
            } else if kind.is_file() && is_gguf(&path) {
                tally::fs_call();
                if let Some(md) = readable(entry.metadata(), &path, &mut self.found.refused) {
                    self.push(path, md.len());
                }
            }
        }
        Ok(())
    }

    /// A symlink in the store: a `.gguf` link is listed or refused ([`Self::link`]); a
    /// symlinked folder is refused ([`SYMLINKED_FOLDER`]), except one at the root with a tenant
    /// name ([`Self::tenant_area`]); a link to any other file, or a dangling one that is not a
    /// `.gguf`, is not a model and is skipped.
    fn symlink(&mut self, path: PathBuf, at_root: bool) -> Result<()> {
        if is_gguf(&path) {
            match self.link(&path) {
                Ok(size) => self.push(path, size),
                Err(reason) => self.refuse(path, reason),
            }
            return Ok(());
        }
        match std::fs::metadata(&path) {
            Ok(md) if md.is_dir() && at_root && is_tenant_named(&path) => self.tenant_area(path, bf_home::same_link)?,
            Ok(md) if md.is_dir() => self.refuse(path, SYMLINKED_FOLDER.into()),
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => self.refuse(path, format!("symlink: {e}")),
        }
        Ok(())
    }

    /// A root folder, or a link to one, whose name is reserved for tenant artifacts
    /// ([`is_tenant_dir_name`]) is never walked. The store's own `tenant/` (the one tenant
    /// artifacts are read from) is skipped silently; any other (`Tenant/`, `tenant./` where the
    /// filesystem tells them apart) is refused ([`RESERVED_FOLDER`]), so `bfi ls` names it.
    /// `is_own` compares `path` to `<store>/tenant`.
    fn tenant_area(&mut self, path: PathBuf, is_own: fn(&Path, &Path) -> std::io::Result<bool>) -> Result<()> {
        let the_tenant_dir = self.root.tenant().is_some() && {
            tally::fs_call();
            is_own(&path, &self.own_link).with_context(|| format!("read {}", path.display()))?
        };
        if !the_tenant_dir {
            self.refuse(path, RESERVED_FOLDER.into());
        }
        Ok(())
    }

    /// The size of the file a `.gguf` symlink resolves to, or why it is not listed.
    fn link(&self, path: &Path) -> Result<u64, String> {
        let md = std::fs::metadata(path).map_err(|e| format!("symlink does not resolve to a file: {e}"))?;
        if !md.is_file() {
            return Err("symlink resolves to a folder, not a GGUF file".into());
        }
        let real = bf_home::canonicalize(path).map_err(|e| format!("symlink: {e}"))?;
        if self.root.is_tenants(&real) {
            return Err(format!("symlink resolves into the store's {TENANT_DIR}/ folder (tenant artifacts are served only through their manifest)"));
        }
        Ok(md.len())
    }

    fn push(&mut self, path: PathBuf, size: u64) {
        self.found.models.push(InstalledModel { name: stem(&path), path, size, provenance: None, adapter: None });
    }

    /// A walk refusal carries the entry's plain name (a file stem, never `tenant/…`), so it
    /// is never taken for a tenant artifact's ([`super::StoreScan::refusal_of`]).
    fn refuse(&mut self, path: PathBuf, reason: String) {
        refuse_into(&mut self.found.refused, path, reason);
    }
}

fn refuse_into(refused: &mut Vec<StoreRefusal>, path: PathBuf, reason: String) {
    refused.push(StoreRefusal { model: Some(stem(&path)), path, reason });
}

/// The ONE classification of a failed read of a walked entry: `Some` value when it was
/// read; `None` when the entry is gone (`NotFound`: removed while the walk ran, skipped) or
/// could not be read for any other reason (reported in `refused`, never failing the scan).
pub(super) fn readable<T>(read: std::io::Result<T>, path: &Path, refused: &mut Vec<StoreRefusal>) -> Option<T> {
    match read {
        Ok(value) => Some(value),
        Err(e) if e.kind() == ErrorKind::NotFound => None,
        Err(e) => {
            refuse_into(refused, path.to_path_buf(), format!("unreadable: {e}"));
            None
        }
    }
}

/// A plain model's name: its file stem, without the numbers of a part.
fn stem(path: &Path) -> String {
    bfi_gguf::model_name(path).unwrap_or_else(|| "unknown".to_string())
}

/// Whether a folder's name is reserved for tenant artifacts ([`is_tenant_dir_name`]).
fn is_tenant_named(path: &Path) -> bool {
    path.file_name().and_then(|f| f.to_str()).is_some_and(is_tenant_dir_name)
}

fn is_gguf(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

