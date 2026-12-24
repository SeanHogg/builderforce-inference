//! `bfi import-ollama` — link Ollama blob-store GGUFs into our store.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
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

/// Import one manifest: `Ok(true)` when its model is linked (already, newly, or repaired),
/// `Ok(false)` (logged) when the manifest has no layer at all, so names no model. A model
/// layer with no digest, or whose blob is missing, is an error: the walk counts it failed.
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
        eprintln!("bfi import-ollama: {}: no model layer (the manifest lists no layers); skipped", manifest_path.display());
        return Ok(false);
    };
    if layer.digest.trim().is_empty() {
        bail!("the model layer ({}) has no digest", layer.media_type);
    }
    let blob = blob_path(blobs, &layer.digest);
    if !blob.is_file() {
        bail!("missing blob {} (the model layer's digest {})", blob.display(), layer.digest);
    }
    let name = model_name_from_manifest(root, manifest_path);
    let dest = dest_root.join(format!("{name}.gguf"));
    match link_state(&dest, &blob)? {
        LinkState::Current => return Ok(true),
        LinkState::Absent => {
            link_file(&blob, &dest, hard_link)?;
            eprintln!("linked {name} -> {}", dest.display());
        }
        LinkState::Stale(why) => {
            fs::remove_file(&dest).with_context(|| format!("remove the stale {}", dest.display()))?;
            link_file(&blob, &dest, hard_link)?;
            eprintln!("repaired {name} ({why}) -> {}", dest.display());
        }
    }
    Ok(true)
}

/// What an import finds at a model's destination.
#[derive(Debug, PartialEq, Eq)]
enum LinkState {
    /// Nothing there.
    Absent,
    /// A link (hard or symbolic) to the blob the manifest names now.
    Current,
    /// A dangling link, or one to an older blob (the model was re-pulled), and why.
    Stale(String),
}

/// The state of `dest` against the blob `blob` (which exists). A failure to read either,
/// other than a dangling link, is an error.
fn link_state(dest: &Path, blob: &Path) -> Result<LinkState> {
    let read = |p: &Path| format!("read {}", p.display());
    match fs::symlink_metadata(dest) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(LinkState::Absent),
        Err(e) => return Err(e).with_context(|| read(dest)),
        Ok(_) => {}
    }
    match fs::metadata(dest) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(LinkState::Stale("a dangling link".into())),
        Err(e) => return Err(e).with_context(|| read(dest)),
    }
    // A hard link (the import's first choice) or a symlink to the blob is current; a
    // re-pulled model's new blob is another file.
    if bf_home::same_file_or_hard_link(dest, blob).with_context(|| format!("compare {} with {}", dest.display(), blob.display()))? {
        Ok(LinkState::Current)
    } else {
        Ok(LinkState::Stale("it linked an older blob".into()))
    }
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
/// links), a symlink, which the store walk follows for a `.gguf`. The symlink names `from`
/// as an absolute path: a relative one (a relative Ollama dir) would resolve against the
/// link's own folder, not the working directory, and dangle.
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
    let from = std::path::absolute(from).with_context(|| format!("absolute path of {}", from.display()))?;
    let context = || format!("symlink {} -> {} (after the hard link failed: {hard})", from.display(), to.display());
    #[cfg(unix)]
    std::os::unix::fs::symlink(&from, to).with_context(context)?;
    #[cfg(windows)]
    std::os::windows::fs::symlink_file(&from, to).with_context(context)?;
    Ok(())
}

#[cfg(test)]
mod tests;
