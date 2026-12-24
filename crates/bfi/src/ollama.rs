//! `bfi import-ollama` — link Ollama blob-store GGUFs into our store.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

const MODEL_LAYER: &str = "application/vnd.ollama.image.model";

#[derive(Debug, Deserialize)]
struct Manifest {
    #[serde(default)]
    layers: Vec<Layer>,
}

#[derive(Debug, Deserialize)]
struct Layer {
    #[serde(default, rename = "mediaType")]
    media_type: String,
    #[serde(default)]
    digest: String,
}

/// Default Ollama models dir: `$OLLAMA_MODELS` or `~/.ollama/models`.
pub fn ollama_models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("OLLAMA_MODELS") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    home_dir().join(".ollama").join("models")
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// What an import did: the models linked (an existing link counts, not as an extra) and the
/// manifests that failed (each printed with its error as it happened).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Imported {
    pub linked: usize,
    pub failed: usize,
}

impl Imported {
    /// The one summary line `bfi import-ollama` prints.
    pub fn summary(&self, from: &Path) -> String {
        let failed = if self.failed > 0 { format!(", {} failed (see above)", self.failed) } else { String::new() };
        format!("imported {} model(s) from {}{failed}", self.linked, from.display())
    }
}

/// Link every GGUF blob referenced by Ollama manifests into `models_dir/ollama/`.
pub fn import_ollama(ollama_dir: &Path, models_dir: &Path) -> Result<Imported> {
    import_with(ollama_dir, models_dir, hard_link)
}

fn hard_link(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::hard_link(from, to)
}

/// [`import_ollama`] with the hard link `hard_link` (a test makes it fail, as across
/// devices, to take the symlink fallback).
fn import_with(ollama_dir: &Path, models_dir: &Path, hard_link: HardLink) -> Result<Imported> {
    let manifests = ollama_dir.join("manifests");
    let blobs = ollama_dir.join("blobs");
    let mut imported = Imported::default();
    if !manifests.exists() {
        eprintln!("no Ollama manifests at {}", manifests.display());
        return Ok(imported);
    }
    let dest_root = models_dir.join("ollama");
    fs::create_dir_all(&dest_root)?;
    let dest = Dest { root: &manifests, blobs: &blobs, dest_root: &dest_root, hard_link };
    dest.walk(&manifests, &mut imported)?;
    Ok(imported)
}

type HardLink = fn(&Path, &Path) -> std::io::Result<()>;

/// Where an import reads from and links into.
struct Dest<'a> {
    root: &'a Path,
    blobs: &'a Path,
    dest_root: &'a Path,
    hard_link: HardLink,
}

impl Dest<'_> {
    fn walk(&self, dir: &Path, imported: &mut Imported) -> Result<()> {
        for ent in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
            let path = ent.with_context(|| format!("read {}", dir.display()))?.path();
            if path.is_dir() {
                self.walk(&path, imported)?;
                continue;
            }
            match import_one(self.root, &path, self.blobs, self.dest_root, self.hard_link) {
                Ok(true) => imported.linked += 1,
                Ok(false) => {}
                Err(e) => {
                    eprintln!("bfi import-ollama: {}: {e:#}", path.display());
                    imported.failed += 1;
                }
            }
        }
        Ok(())
    }
}

fn import_one(root: &Path, manifest_path: &Path, blobs: &Path, dest_root: &Path, hard_link: HardLink) -> Result<bool> {
    let text = fs::read_to_string(manifest_path)?;
    let man: Manifest = serde_json::from_str(&text)
        .with_context(|| format!("manifest {}", manifest_path.display()))?;
    let layer = man
        .layers
        .iter()
        .find(|l| l.media_type == MODEL_LAYER)
        .or_else(|| man.layers.last());
    let Some(layer) = layer else {
        return Ok(false);
    };
    if layer.digest.is_empty() {
        return Ok(false);
    }
    let blob = blob_path(blobs, &layer.digest);
    if !blob.exists() {
        eprintln!("missing blob {} for {}", blob.display(), manifest_path.display());
        return Ok(false);
    }
    let name = model_name_from_manifest(root, manifest_path);
    let dest = dest_root.join(format!("{name}.gguf"));
    if dest.exists() {
        return Ok(true);
    }
    link_file(&blob, &dest, hard_link)?;
    eprintln!("linked {name} -> {}", dest.display());
    Ok(true)
}

fn blob_path(blobs: &Path, digest: &str) -> PathBuf {
    let d = digest.trim();
    let file = d.replace(':', "-");
    blobs.join(file)
}

/// `manifests/registry.ollama.ai/library/llama3.2/latest` → `llama3.2-latest`.
fn model_name_from_manifest(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    let parts: Vec<String> = rel
        .iter()
        .filter_map(|s| s.to_str().map(|s| s.to_string()))
        .collect();
    if parts.len() >= 2 {
        let tag = parts.last().unwrap();
        let name = parts.get(parts.len() - 2).unwrap();
        format!("{name}-{tag}")
    } else if let Some(stem) = path.file_name().and_then(|s| s.to_str()) {
        stem.to_string()
    } else {
        "model".into()
    }
}

/// Hard-link `from` to `to`; where that fails (another device, a filesystem without hard
/// links), a symlink, which the store walk follows for a `.gguf`.
fn link_file(from: &Path, to: &Path, hard_link: HardLink) -> Result<()> {
    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent)?;
    }
    if to.exists() {
        return Ok(());
    }
    let Err(hard) = hard_link(from, to) else {
        return Ok(());
    };
    let context = || format!("symlink {} -> {} (after the hard link failed: {hard})", from.display(), to.display());
    #[cfg(unix)]
    std::os::unix::fs::symlink(from, to).with_context(context)?;
    #[cfg(windows)]
    std::os::windows::fs::symlink_file(from, to).with_context(context)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_empty_ollama_dir() {
        let ollama = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        let n = import_ollama(ollama.path(), store.path()).unwrap().linked;
        assert_eq!(n, 0);
    }

    /// An Ollama dir holding one model (`llama3.2:latest`, blob `GGUF-FAKE`); returns its
    /// manifests folder for the model.
    fn fake_ollama(ollama: &Path) -> PathBuf {
        let man_dir = ollama.join("manifests").join("registry.ollama.ai").join("library").join("llama3.2");
        fs::create_dir_all(&man_dir).unwrap();
        let blobs = ollama.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        fs::write(blobs.join("sha256-abc123def"), b"GGUF-FAKE").unwrap();
        let manifest = serde_json::json!({
            "schemaVersion": 2,
            "layers": [
                { "mediaType": "application/vnd.ollama.image.params", "digest": "sha256:skip" },
                { "mediaType": "application/vnd.ollama.image.model", "digest": "sha256:abc123def" }
            ]
        });
        fs::write(man_dir.join("latest"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        man_dir
    }

    #[test]
    fn import_links_model_layer() {
        let ollama = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        fake_ollama(ollama.path());

        let n = import_ollama(ollama.path(), store.path()).unwrap().linked;
        assert_eq!(n, 1);
        let dest = store.path().join("ollama").join("llama3.2-latest.gguf");
        assert!(dest.exists());
        assert_eq!(fs::read(&dest).unwrap(), b"GGUF-FAKE");

        let n2 = import_ollama(ollama.path(), store.path()).unwrap().linked;
        assert_eq!(n2, 1);
    }

    #[test]
    fn regression_a_failed_manifest_is_reported_and_counted_never_dropped() {
        // regression: `if let Ok(..)` dropped a manifest that failed to import, silently.
        let ollama = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        let man_dir = fake_ollama(ollama.path());
        fs::write(man_dir.join("broken"), b"{ not json").unwrap();
        let imported = import_ollama(ollama.path(), store.path()).unwrap();
        assert_eq!(imported, Imported { linked: 1, failed: 1 });
        let line = imported.summary(ollama.path());
        assert!(line.starts_with("imported 1 model(s) from ") && line.ends_with(", 1 failed (see above)"), "{line}");
        assert!(!Imported { linked: 2, failed: 0 }.summary(ollama.path()).contains("failed"));
    }

    #[cfg(unix)]
    #[test]
    fn regression_an_import_that_fell_back_to_a_symlink_is_listed_and_resolves() {
        // regression: the store walk skipped every symlink, so an import across devices (the
        // hard link fails, the symlink fallback runs) vanished from `bfi ls` and serving.
        let ollama = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        fake_ollama(ollama.path());
        fn cross_device(_: &Path, _: &Path) -> std::io::Result<()> {
            Err(std::io::Error::other("simulated EXDEV: the blob store is on another device"))
        }
        assert_eq!(import_with(ollama.path(), store.path(), cross_device).unwrap().linked, 1);
        let dest = store.path().join("ollama").join("llama3.2-latest.gguf");
        assert!(fs::symlink_metadata(&dest).unwrap().file_type().is_symlink(), "the fallback ran");

        let scan = bfi_runtime::scan_store(store.path()).unwrap();
        let listed: Vec<(&str, u64)> = scan.models.iter().map(|m| (m.name.as_str(), m.size)).collect();
        assert_eq!(listed, vec![("llama3.2-latest", 9)], "{:?}", scan.refused);
        assert_eq!(scan.resolve_in_store(store.path(), "llama3.2-latest").map(|r| r.path), Ok(dest.clone()), "by its listed name");
        assert_eq!(scan.resolve_in_store(store.path(), "ollama/llama3.2-latest.gguf").map(|r| r.path), Ok(dest));
    }

    #[test]
    fn blob_path_colon_to_dash() {
        let root = PathBuf::from("blobs");
        let p = blob_path(&root, "sha256:deadbeef");
        assert_eq!(p, root.join("sha256-deadbeef"));
    }
}
