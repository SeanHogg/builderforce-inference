//! A manifest's `files[].path` (own-model spec §2) on disk: where a listed file sits inside
//! its artifact directory, whether the file there has the listed size, and which two paths
//! name one file. Which paths are refused at all is `crate::artifact_path`.

use std::collections::hash_map::{Entry, HashMap};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use super::{tally, ArtifactFile, MANIFEST_FILE};
use crate::artifact_path::{folded_path, safe_path};
pub use crate::artifact_path::{is_blank, MAX_ARTIFACT_PATH_LENGTH};

impl ArtifactFile {
    /// `path` as a path INSIDE the artifact directory, held to BuilderForce's
    /// `isSafeArtifactPath`: at most [`MAX_ARTIFACT_PATH_LENGTH`] UTF-16 units of
    /// `/`-separated segments, none `..`, `.`, empty or blank, with no root, drive or stream
    /// (`:`) and no `\` (so a manifest escapes on no platform, and one path names one file
    /// everywhere). Anything else is a refusal reason. (A lone UTF-16 surrogate, which
    /// TypeScript also refuses, cannot reach here: a Rust `String` cannot hold one.)
    pub fn relative_path(&self) -> Result<PathBuf, String> {
        safe_path(&self.path).map_err(|why| format!("{MANIFEST_FILE}: file path {:?} {why}", self.path))
    }

    /// This file's path inside the artifact directory `dir` ([`Self::relative_path`]), as
    /// the canonical path it resolves to (what is opened is what was checked; spelled
    /// without Windows' `\\?\` prefix, [`bf_home::canonicalize`]). Refused when `dir` is
    /// itself a symlink, or when the file on disk resolves (through a symlink) outside
    /// `dir`'s canonical path. A file not on disk (or `dir` not on disk) is its joined path:
    /// the caller reports it missing. Any other I/O failure is a refusal.
    pub fn path_in(&self, dir: &Path) -> Result<PathBuf, String> {
        ArtifactDir::open(dir)?.path_of(self)
    }

    /// The size of this file at `path` on disk, refused when it is not the manifest's
    /// `bytes` (a partial, truncated or swapped file). A size check only, never a hash.
    pub fn size_on_disk(&self, path: &Path) -> Result<u64, String> {
        let len = std::fs::metadata(path).map_err(|e| format!("{}: {e}", self.path))?.len();
        self.checked_size(len)
    }

    /// [`Self::size_on_disk`]'s check, for a size already read.
    pub(crate) fn checked_size(&self, len: u64) -> Result<u64, String> {
        if len != self.bytes {
            return Err(format!("{}: {len} bytes on disk, the manifest says {}", self.path, self.bytes));
        }
        Ok(len)
    }
}

/// One folded name in the tree of the files read so far ([`colliding_paths`]).
struct FoldedName<'a> {
    /// The first file listed at or below this name.
    first: &'a str,
    /// Whether `first` is a file AT this name, rather than below it.
    is_file: bool,
    children: HashMap<String, FoldedName<'a>>,
}

/// The first two of `files` that cannot both exist on some platform ([`folded_path`]): one name,
/// or one a folder the other needs. The rule is BuilderForce's `collidingPaths`
/// (`@builderforce/model-artifact`'s `artifactFileSet.ts`), the same on every platform. Linear in
/// the total segments. `files` are already safe paths, so [`MAX_ARTIFACT_PATH_LENGTH`] bounds the tree's depth.
pub(super) fn colliding_paths(files: &[ArtifactFile]) -> Option<(&str, &str)> {
    let mut root: HashMap<String, FoldedName> = HashMap::new();
    for path in files.iter().map(|f| f.path.as_str()) {
        let folded = folded_path(path);
        let mut segments = folded.split('/').peekable();
        let mut level = &mut root;
        while let Some(segment) = segments.next() {
            let is_file = segments.peek().is_none();
            let name = match level.entry(segment.to_string()) {
                // A known name conflicts where this path ends, and on the way there when a file has it.
                Entry::Occupied(known) if is_file || known.get().is_file => return Some((known.get().first, path)),
                Entry::Occupied(known) => known.into_mut(),
                Entry::Vacant(free) => free.insert(FoldedName { first: path, is_file, children: HashMap::new() }),
            };
            level = &mut name.children;
        }
    }
    None
}

/// An artifact directory resolved ONCE, for every file its manifest lists: the containment
/// rule of [`ArtifactFile::path_in`].
pub(crate) struct ArtifactDir<'a> {
    dir: &'a Path,
    /// `dir`'s canonical path; `None` when it is not on disk.
    root: Option<PathBuf>,
}

impl<'a> ArtifactDir<'a> {
    /// Refused when `dir` is itself a symlink, or cannot be read.
    pub(crate) fn open(dir: &'a Path) -> Result<Self, String> {
        tally::artifact_dir();
        tally::fs_call();
        let root = match std::fs::symlink_metadata(dir) {
            Ok(md) if md.file_type().is_symlink() => {
                return Err(format!("{MANIFEST_FILE}: artifact directory {} is a symlink", dir.display()));
            }
            Ok(_) => {
                tally::fs_call();
                Some(bf_home::canonicalize(dir).map_err(|e| io_refusal(dir, &e))?)
            }
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(io_refusal(dir, &e)),
        };
        Ok(Self { dir, root })
    }

    /// Where `file` sits in this directory ([`ArtifactFile::path_in`]).
    pub(crate) fn path_of(&self, file: &ArtifactFile) -> Result<PathBuf, String> {
        let path = self.dir.join(file.relative_path()?);
        let Some(root) = &self.root else { return Ok(path) };
        tally::fs_call();
        match bf_home::canonicalize(&path) {
            Ok(real) if real.starts_with(root) => Ok(real),
            Ok(_) => Err(format!("{MANIFEST_FILE}: file path {:?} resolves outside the artifact directory", file.path)),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(path),
            Err(e) => Err(io_refusal(&path, &e)),
        }
    }
}

fn io_refusal(what: &Path, e: &std::io::Error) -> String {
    format!("{MANIFEST_FILE}: {}: {e}", what.display())
}

#[cfg(test)]
mod tests;
