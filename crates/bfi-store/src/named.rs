//! Which models of the store a name may mean: the one rule for what `bfi rm` refuses as more
//! than one model, and for what `bfi ls` tells apart by path.

use std::path::{Path, PathBuf};

use bfi_gguf::model_files;
use bfi_runtime::StoreScan;

use super::{ls_line, StoreEntry};

/// A model of the store that is not a tenant's, whole or with a part missing.
pub(super) struct Named {
    name: String,
    /// Those that are there, the first part first.
    pub(super) files: Vec<PathBuf>,
}

impl Named {
    /// Every one in `scan`. A tenant model has its `tenant/<id>` name to itself.
    pub(super) fn all(scan: &StoreScan) -> Vec<Self> {
        let whole = scan.models.iter().filter(|m| m.provenance.is_none() && m.adapter.is_none());
        let whole = whole.map(|m| (m.name.clone(), model_files(&m.path)));
        whole.chain(scan.incomplete()).map(|(name, files)| Self { name, files }).collect()
    }

    /// Whether `name` may mean this model: its name, or the stem, name or path of one of its
    /// files. In any letter case for the name and the stem, as a file system may have it.
    pub(super) fn answers_to(&self, name: &str) -> bool {
        self.name.eq_ignore_ascii_case(name) || self.is_at(name) || self.files.iter().any(|file| is_named(file, name))
    }

    /// Whether `name` is its listed name to the letter, as a name that runs it must be.
    pub(super) fn is_listed_as(&self, name: &str) -> bool {
        self.name == name
    }

    pub(super) fn first_file(&self) -> Option<&Path> {
        self.files.first().map(PathBuf::as_path)
    }

    /// Whether `path` is one of its files: that is never another model's.
    pub(super) fn is_at(&self, path: &str) -> bool {
        self.files.iter().any(|file| file == Path::new(path) || file.to_string_lossy() == path)
    }
}

/// Whether `name` is the name or the stem of `file`.
fn is_named(file: &Path, name: &str) -> bool {
    file.file_name().and_then(|s| s.to_str()) == Some(name)
        || file.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case(name))
}

/// The `bfi ls` rows of the models in `scan`, in their order. One whose name may mean another
/// model too has its path, which `bfi run` and `bfi rm` take, and says when it is the one that
/// its name runs: asked of the resolution `bfi run` uses, never guessed from the order.
pub fn ls_lines(scan: &StoreScan) -> Vec<String> {
    let named = Named::all(scan);
    let row = |m: &StoreEntry| {
        let line = ls_line(m);
        if named.iter().filter(|other| other.answers_to(&m.name)).count() < 2 {
            return line;
        }
        let runs = scan.resolve(&m.name).is_ok_and(|found| found.via == m.path);
        let mark = if runs { format!("  (bfi run {} loads this one)", m.name) } else { String::new() };
        format!("{line:<46} {}{mark}", m.path.display())
    };
    scan.models.iter().map(row).collect()
}
