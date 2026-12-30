//! Which of a manifest's files a GGUF model is opened by.

use bfi_gguf::PartName;

use super::{ArtifactFile, ArtifactManifest};

impl ArtifactManifest {
    /// The listed GGUFs a model may be opened by, in the manifest's order: every one but the
    /// later parts of a model in several, which its first part leads to.
    pub fn model_ggufs(&self) -> impl Iterator<Item = &ArtifactFile> {
        let is_later_part = |f: &ArtifactFile| PartName::parse(&f.path).is_some_and(|name| name.no() > 1);
        self.files.iter().filter(move |f| f.is_gguf() && !is_later_part(f))
    }
}
