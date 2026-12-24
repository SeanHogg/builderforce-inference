//! The walk over a store's plain models: every `.gguf` file outside the store's `tenant/`
//! folder (tenant artifacts are read only through their manifest, by
//! [`super::tenant_artifact_dirs`]).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use super::{InstalledModel, StoreRefusal};
use crate::manifest::{is_tenant_dir_name, TENANT_DIR};

/// What the walk found: the plain models, and every `.gguf` link it would not list (with
/// the reason), so nothing is dropped silently.
#[derive(Debug, Default)]
pub(super) struct Walked {
    pub models: Vec<InstalledModel>,
    pub refused: Vec<StoreRefusal>,
}

/// Plain `.gguf` models (the extension in any case) under `store`.
///
/// - The store's own `tenant/` folder is never descended: a root folder whose name passes
///   [`is_tenant_dir_name`] AND that IS `<store>/tenant` ([`same_dir`]). On Windows and
///   macOS `Tenant` is that folder and is skipped; where the filesystem tells `Tenant` from
///   `tenant` (Linux), a separate `Tenant/` folder is an ordinary model folder and walked.
/// - A symlinked folder is never descended (no loop, no way round the `tenant/` skip).
/// - A symlinked `.gguf` (an import that fell back to a symlink, e.g. `bfi import ollama`)
///   is followed: listed when it resolves to a file, refused when it is dangling, resolves
///   to a folder, or resolves into `<store>/tenant`.
pub(super) fn plain_models(store: &Path) -> Result<Walked> {
    let tenant_dir = store.join(TENANT_DIR);
    let tenant = match bf_home::canonicalize(&tenant_dir) {
        Ok(real) => Some(real),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).with_context(|| format!("read {}", tenant_dir.display())),
    };
    let mut walk = Walk { tenant, found: Walked::default() };
    walk.dir(store, true)?;
    Ok(walk.found)
}

struct Walk {
    /// The canonical `<store>/tenant`, when there is one.
    tenant: Option<PathBuf>,
    found: Walked,
}

impl Walk {
    fn dir(&mut self, dir: &Path, at_root: bool) -> Result<()> {
        for entry in std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
            let entry = entry.with_context(|| format!("read {}", dir.display()))?;
            let path = entry.path();
            let kind = entry.file_type().with_context(|| format!("read {}", path.display()))?;
            if kind.is_dir() {
                if !(at_root && self.is_store_tenant(&path)?) {
                    self.dir(&path, false)?;
                }
                continue;
            }
            if !is_gguf(&path) {
                continue;
            }
            if kind.is_symlink() {
                match self.link(&path) {
                    Ok(size) => self.push(path, size),
                    Err(reason) => self.found.refused.push(StoreRefusal { model: Some(stem(&path)), path, reason }),
                }
            } else if kind.is_file() {
                let size = entry.metadata().with_context(|| format!("read {}", path.display()))?.len();
                self.push(path, size);
            }
        }
        Ok(())
    }

    /// Whether the root folder `path` is the store's `tenant/` folder.
    fn is_store_tenant(&self, path: &Path) -> Result<bool> {
        let named = path.file_name().and_then(|f| f.to_str()).is_some_and(is_tenant_dir_name);
        match (&self.tenant, named) {
            (Some(tenant), true) => same_dir(path, tenant).with_context(|| format!("read {}", path.display())),
            _ => Ok(false),
        }
    }

    /// The size of the file a `.gguf` symlink resolves to, or why it is not listed.
    fn link(&self, path: &Path) -> Result<u64, String> {
        let md = std::fs::metadata(path).map_err(|e| format!("symlink does not resolve to a file: {e}"))?;
        if !md.is_file() {
            return Err("symlink resolves to a folder, not a GGUF file".into());
        }
        let real = bf_home::canonicalize(path).map_err(|e| format!("symlink: {e}"))?;
        if self.tenant.as_deref().is_some_and(|tenant| real.starts_with(tenant)) {
            return Err(format!("symlink resolves into the store's {TENANT_DIR}/ folder (tenant artifacts are served only through their manifest)"));
        }
        Ok(md.len())
    }

    fn push(&mut self, path: PathBuf, size: u64) {
        self.found.models.push(InstalledModel { name: stem(&path), path, size, provenance: None, adapter: None });
    }
}

/// A plain model's name: its file stem.
fn stem(path: &Path) -> String {
    path.file_stem().and_then(|s| s.to_str()).unwrap_or("unknown").to_string()
}

fn is_gguf(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// Whether `a` and `b` are the same directory: the same device and inode on Unix (whatever
/// the case or spelling of either path); the same canonical path elsewhere (Windows'
/// canonical form carries each name's case as stored, so `Tenant` and `tenant` agree
/// exactly when they are one folder).
#[cfg(unix)]
fn same_dir(a: &Path, b: &Path) -> std::io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let (a, b) = (std::fs::metadata(a)?, std::fs::metadata(b)?);
    Ok(a.dev() == b.dev() && a.ino() == b.ino())
}

#[cfg(not(unix))]
fn same_dir(a: &Path, b: &Path) -> std::io::Result<bool> {
    Ok(bf_home::canonicalize(a)? == bf_home::canonicalize(b)?)
}
