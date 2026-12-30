//! Models in several files ([`PartName`]) in the store: one model each, and only with all of
//! its files.

use std::collections::BTreeMap;
use std::path::PathBuf;

use bfi_gguf::PartName;

use super::walk::Walked;
use super::{InstalledModel, StoreRefusal, StoreScan};

/// What the walk found, with the parts of a model as one: at its first file, of the size of
/// all of them. A model with a part missing is refused with that part's name. The file system
/// is not asked again.
pub(super) fn joined(walked: Walked) -> Walked {
    let mut found = Walked { models: Vec::new(), refused: walked.refused };
    // By the first part's path, whether that file is there or not: each part's number and size.
    let mut in_parts: BTreeMap<PathBuf, (PartName, BTreeMap<u16, u64>)> = BTreeMap::new();
    for model in walked.models {
        match PartName::of(&model.path) {
            None => found.models.push(model),
            Some(name) => {
                let first = model.path.with_file_name(name.with_no(1));
                let no = name.no();
                in_parts.entry(first).or_insert_with(|| (name, BTreeMap::new())).1.insert(no, model.size);
            }
        }
    }
    for (first, (name, sizes)) in in_parts {
        match (1..=name.count()).find(|no| !sizes.contains_key(no)) {
            None => found.models.push(InstalledModel {
                name: name.model().to_string(),
                path: first,
                size: sizes.values().sum(),
                provenance: None,
                adapter: None,
            }),
            Some(missing) => {
                let there = sizes.keys().next().map_or(first.clone(), |no| first.with_file_name(name.with_no(*no)));
                // By its path: another model may have the same name.
                let (file, path) = (name.with_no(missing), there.display());
                let reason = format!("{file} is missing: bfi pull the model again, or bfi rm \"{path}\"");
                found.refused.push(StoreRefusal { path: there, reason, model: Some(name.model().to_string()) });
            }
        }
    }
    found
}

impl StoreScan {
    /// The files that are there of each model the store has some parts of and not all, with the
    /// model's name: it is refused, not listed, and `bfi rm` still removes what is left of it.
    pub fn incomplete(&self) -> Vec<(String, Vec<PathBuf>)> {
        // By the first part's path: a part that is itself refused (a link to nothing) is one of
        // the model's, and has a refusal of its own.
        let mut found = BTreeMap::new();
        for path in self.refused.iter().map(|r| &r.path) {
            if let Some(name) = PartName::of(path) {
                let first = path.with_file_name(name.with_no(1));
                found.entry(first).or_insert_with(|| {
                    let mut files = name.files_beside(path);
                    files.retain(|file| file.symlink_metadata().is_ok_and(|md| !md.is_dir()));
                    (name.model().to_string(), files)
                });
            }
        }
        found.into_values().filter(|(_, files)| !files.is_empty()).collect()
    }
}

#[cfg(test)]
mod tests;
