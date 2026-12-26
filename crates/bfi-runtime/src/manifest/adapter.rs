//! Which of a `lora-adapter` artifact's files are its weights and its configuration: the rule
//! BuilderForce's `tenantCatalog.ts` (`adapterWeights`) picks them by, so one adapter opens the
//! same two files in both. The shared golden fixture's `adapterWeights` cases are the spec.

use bfi_models::lora::{ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE};

use super::{ArtifactFile, ArtifactManifest, MANIFEST_FILE};

/// The extension of a weights file under another name (in any case).
const WEIGHTS_EXTENSION: &str = ".safetensors";

/// The two files an adapter is loaded from, side by side in one folder.
#[derive(Debug, PartialEq)]
pub struct AdapterFiles<'a> {
    pub config: &'a ArtifactFile,
    pub weights: &'a ArtifactFile,
}

/// `path` as its folder (with the trailing `/`; empty at the root) and its file name.
fn split_name(path: &str) -> (&str, &str) {
    path.split_at(path.rfind('/').map_or(0, |at| at + 1))
}

impl AdapterFiles<'_> {
    /// The folder both files are in, relative to the artifact's (empty at its root).
    pub fn folder(&self) -> &str {
        split_name(&self.weights.path).0
    }

    /// The weights' file name in [`Self::folder`].
    pub fn weights_name(&self) -> &str {
        split_name(&self.weights.path).1
    }
}

impl ArtifactManifest {
    /// The adapter's files, whatever order they are listed in: the weights are
    /// [`ADAPTER_WEIGHTS_FILE`] at the root, else the ONE file of that name in a folder (a PEFT
    /// bundle), else the ONE safetensors file; the configuration is [`ADAPTER_CONFIG_FILE`]
    /// beside them. Several candidates (a training run's `checkpoint-*` folders) are refused: a
    /// guess would load another checkpoint without a word.
    pub fn adapter_files(&self) -> Result<AdapterFiles<'_>, String> {
        let weights = self.adapter_weights()?;
        let config = format!("{}{ADAPTER_CONFIG_FILE}", split_name(&weights.path).0);
        let config = self.files.iter().find(|f| f.path == config).ok_or_else(|| unlisted(&config))?;
        Ok(AdapterFiles { config, weights })
    }

    fn adapter_weights(&self) -> Result<&ArtifactFile, String> {
        let (mut named, mut tensors) = (Vec::new(), Vec::new());
        for file in &self.files {
            match split_name(&file.path) {
                ("", ADAPTER_WEIGHTS_FILE) => return Ok(file),
                (_, ADAPTER_WEIGHTS_FILE) => named.push(file),
                _ if file.path.to_lowercase().ends_with(WEIGHTS_EXTENSION) => tensors.push(file),
                _ => {}
            }
        }
        match (if named.is_empty() { tensors } else { named }).as_slice() {
            [] => Err(unlisted(ADAPTER_WEIGHTS_FILE)),
            [one] => Ok(one),
            [first, second, ..] => Err(format!(
                "lora-adapter artifact lists several possible weights files ({}, {}) and no root {ADAPTER_WEIGHTS_FILE}",
                first.path, second.path
            )),
        }
    }
}

fn unlisted(name: &str) -> String {
    format!("lora-adapter artifact does not list {name} in its {MANIFEST_FILE}")
}
