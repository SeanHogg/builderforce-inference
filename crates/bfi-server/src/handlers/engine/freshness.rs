//! Whether the files an engine was loaded from are still the ones on disk: a cheap stamp of
//! each (its metadata, never its bytes), read before the load and once more by each request
//! that would reuse the engine.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use bfi_runtime::manifest::{ArtifactManifest, Provenance, MANIFEST_FILE};
use bfi_runtime::{name_lookups, LoraDir, Resolved, StoreScan, ADAPTER_CONFIG_FILE};

use super::{reaches_tenant, spans};

/// Which file a path led to: its device and inode.
#[cfg(unix)]
type FileId = (u64, u64);
/// Which file a path led to, as far as std tells: when it was created.
#[cfg(not(unix))]
type FileId = Option<SystemTime>;

#[cfg(unix)]
fn file_id(md: &std::fs::Metadata) -> FileId {
    use std::os::unix::fs::MetadataExt;
    (md.dev(), md.ino())
}

#[cfg(not(unix))]
fn file_id(md: &std::fs::Metadata) -> FileId {
    // A filesystem that keeps no creation time leaves the length and modification time.
    md.created().ok()
}

#[derive(Debug, Clone, PartialEq)]
struct Stamp {
    len: u64,
    modified: SystemTime,
    id: FileId,
}

/// What a path led to.
#[derive(Debug, Clone, PartialEq)]
enum Found {
    File(Stamp),
    Nothing,
    /// It cannot be told, so it never passes for unchanged.
    Unknown,
}

/// The OS error of a link that leads back to itself (std's kind for it is not stable yet).
const LINK_LOOP: i32 = if cfg!(windows) {
    1921 // ERROR_CANT_RESOLVE_FILENAME
} else if cfg!(any(target_os = "linux", target_os = "android")) {
    40 // ELOOP
} else {
    62 // ELOOP on macOS and the BSDs
};

impl Found {
    /// What is at `path` (through any link). A file that cannot be read is logged.
    fn at(path: &Path) -> Self {
        use std::io::ErrorKind::{InvalidFilename, NotADirectory, NotFound};
        let read = || -> std::io::Result<Stamp> {
            let md = std::fs::metadata(path)?;
            Ok(Stamp { len: md.len(), modified: md.modified()?, id: file_id(&md) })
        };
        match read() {
            Ok(stamp) => Self::File(stamp),
            // The last two: a model's name (`org/m:Q4`) need not be one a file can have.
            Err(e) if matches!(e.kind(), NotFound | NotADirectory | InvalidFilename) => Self::Nothing,
            // It leads to no file, as resolution finds too.
            Err(e) if e.raw_os_error() == Some(LINK_LOOP) => Self::Nothing,
            Err(e) => {
                eprintln!("bfi serve: {}: {e}", path.display());
                Self::Unknown
            }
        }
    }
}

/// A file as it was when it was stamped.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct StampedFile {
    path: PathBuf,
    found: Found,
}

impl StampedFile {
    pub(super) fn now(path: PathBuf) -> Self {
        Self { found: Found::at(&path), path }
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    /// This very file, reached by `path`: unchanged while `path` leads to it.
    pub(super) fn reached_by(&self, path: &Path) -> Self {
        Self { path: path.to_path_buf(), found: self.found.clone() }
    }

    /// Whether the file was there when it was stamped.
    pub(super) fn was_there(&self) -> bool {
        matches!(self.found, Found::File(_))
    }

    /// Whether the path still leads to the same file, or still to none.
    pub(super) fn is_unchanged(&self) -> bool {
        self.found != Found::Unknown && Found::at(&self.path) == self.found
    }
}

/// The two files `adapter` is loaded from.
pub(super) fn adapter_files(adapter: &LoraDir) -> Vec<StampedFile> {
    [ADAPTER_CONFIG_FILE, &adapter.weights_file].map(|name| StampedFile::now(adapter.dir.join(name))).into()
}

/// The files that decide what the store model `name` leads to ([`name_lookups`]), stamped
/// BEFORE it is resolved, so one changed meanwhile never passes for what it was resolved by.
/// None for a tenant model, which its manifests decide ([`Origin::of`]).
///
/// Accepted limit: a NEW file that wins by path order (a second GGUF of a listed stem, an
/// earlier one in the folder of an adapter's pulled base) is in no stamp, so it is noticed
/// only when something else has the store scanned again. Noticing it would take a walk over
/// the store for each request.
pub(super) fn looked_at(store: &Path, name: &str) -> Vec<StampedFile> {
    if reaches_tenant(name) {
        return Vec::new();
    }
    name_lookups(name, store, StampedFile::now)
}

/// An artifact a tenant model is made of: its model name, and the tenant it belongs to.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Artifact {
    name: String,
    tenant_id: i64,
}

/// How a model was found: what its name was resolved by, besides the files it loads.
#[derive(Debug)]
pub(super) struct Origin {
    /// The journey trace a tenant model's manifest names, if it names one.
    pub(super) trace_id: Option<String>,
    /// The path that led to its GGUF, before any link was followed.
    pub(super) via: PathBuf,
    /// A plain model's [`looked_at`]; a tenant model's manifests, which say it is installed
    /// (its own and, for an adapter, its tenant base's), and the GGUFs listed before the one
    /// it loads, which are not there.
    pub(super) resolved_by: Vec<StampedFile>,
    /// A tenant model's own artifact and, for an adapter, its tenant base.
    pub(super) artifacts: Vec<Artifact>,
}

impl Origin {
    /// The origin of the server's configured model, whose GGUF is `path`.
    pub(super) fn configured(path: &Path) -> Self {
        Self { trace_id: None, via: path.to_path_buf(), resolved_by: Vec::new(), artifacts: Vec::new() }
    }

    /// The origin of the model `name`, which `scan` resolved to `model` by `looked_at`.
    pub(super) fn of(scan: &StoreScan, name: &str, model: &Resolved, looked_at: Vec<StampedFile>) -> Self {
        let mut via = model.via.clone();
        if !reaches_tenant(name) {
            return Self { trace_id: None, via, resolved_by: looked_at, artifacts: Vec::new() };
        }
        let (mut resolved_by, mut artifacts) = (Vec::new(), Vec::new());
        let is_gguf_of = |path: &Path, adapter: Option<&LoraDir>| adapter.is_none() && path == model.path;
        for m in &scan.models {
            let is_gguf = is_gguf_of(&m.path, m.adapter.as_ref());
            let Some(p) = m.provenance.as_ref().filter(|_| is_gguf || m.name == name) else { continue };
            resolved_by.push(manifest_of(p));
            artifacts.push(Artifact { name: m.name.clone(), tenant_id: p.manifest.tenant_id });
            if is_gguf {
                let (absent, first) = listed_gguf(p);
                resolved_by.extend(absent);
                via = first.unwrap_or(via);
            }
        }
        Self { trace_id: model.trace_id.clone(), via, resolved_by, artifacts }
    }

    /// The trace a load of it is reported under: a tenant model whose manifest names none
    /// starts one of its own. `None` for any other model.
    pub(super) fn load_trace(&self) -> Option<String> {
        self.trace_id.clone().or_else(|| (!self.artifacts.is_empty()).then(spans::new_trace))
    }
}

/// The manifest `p` was read from.
fn manifest_of(p: &Provenance) -> StampedFile {
    let mut file = StampedFile::now(p.dir.join(MANIFEST_FILE));
    // One replaced since the scan read it is not the one the model resolved by: it is never
    // taken for unchanged, so the model is resolved again.
    match ArtifactManifest::read_in(&p.dir) {
        Ok(manifest) if manifest == p.manifest => {}
        Ok(_) => file.found = Found::Unknown,
        Err(reason) => {
            eprintln!("bfi serve: {}: {reason}", p.dir.display());
            file.found = Found::Unknown;
        }
    }
    file
}

/// The first GGUF the manifest `p` lists that is on disk (the one the store loads), by its
/// path in the artifact's folder, which may be a link; and those listed before it.
fn listed_gguf(p: &Provenance) -> (Vec<StampedFile>, Option<PathBuf>) {
    let mut absent = Vec::new();
    for listed in p.manifest.files.iter().filter(|f| f.is_gguf()) {
        let path = p.dir.join(&listed.path);
        let file = StampedFile::now(path.clone());
        if path.is_file() {
            return (absent, Some(path));
        }
        absent.push(file);
    }
    (absent, None)
}

#[cfg(test)]
mod tests;
