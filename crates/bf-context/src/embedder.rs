//! The service's embedder: the ONE embedding model, loaded once, lazily, shared by every
//! workspace index.
//!
//! The model is Bonsai 4B on bfi's own engine (`bfi_runtime::Engine`): the model's hidden
//! state by the one recipe in `bfi_models::embed` (last-token pooling, L2). Its GGUF is the
//! file the editor's model store already holds — the launcher names it with
//! `BF_CONTEXT_EMBED_GGUF` and the catalog's id for it with `BF_CONTEXT_EMBED_MODEL`, so
//! the model id is written in one place (builderforce-memory's declared chain) and never
//! here. With neither set, or the file missing, the index serves keyword + structure and
//! `state()` says why.
//!
//! The fingerprint is `bf_index::embed::embedding_fingerprint`, built from the id, the
//! recipe's revision and the width read from the GGUF header — known before the model loads,
//! because it keys the stored vectors. Loading the weights must not delay keyword search, so
//! indexes open with this handle immediately and it resolves the real model on first use.

use anyhow::{anyhow, Result};
use bf_index::Embedder;
use serde::Serialize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

/// The env var naming the embedding model's GGUF.
pub const EMBED_GGUF_ENV: &str = "BF_CONTEXT_EMBED_GGUF";
/// The env var naming the model's catalog id (the fingerprint's `model`).
pub const EMBED_MODEL_ENV: &str = "BF_CONTEXT_EMBED_MODEL";
/// Who runs the model, as the fingerprint spells it.
pub const EMBED_VENDOR: &str = "bfi";

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum EmbedderState {
    Loading,
    Ready,
    Unavailable,
    Disabled,
}

/// Which model to embed with: its GGUF and the id the fingerprint records.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbedModel {
    pub gguf: PathBuf,
    pub model_id: String,
}

impl EmbedModel {
    /// The launcher's choice, or none when either variable is unset or empty.
    pub fn from_env() -> Option<Self> {
        Self::from_values(std::env::var(EMBED_GGUF_ENV).ok(), std::env::var(EMBED_MODEL_ENV).ok())
    }

    pub fn from_values(gguf: Option<String>, model_id: Option<String>) -> Option<Self> {
        let gguf = gguf.map(|v| v.trim().to_string()).filter(|v| !v.is_empty())?;
        let model_id = model_id.map(|v| v.trim().to_string()).filter(|v| !v.is_empty())?;
        Some(Self { gguf: PathBuf::from(gguf), model_id })
    }
}

pub struct LazyEmbedder {
    model: Option<EmbedModel>,
    cell: OnceLock<Result<Loaded, String>>,
    /// The model's width, once its header could be read; a failure is tried again.
    dimension: OnceLock<usize>,
    /// Why the header could not be read when the model was last wanted.
    header_error: Mutex<Option<String>>,
}

#[cfg(feature = "embeddings")]
struct Loaded(Mutex<bfi_runtime::Engine>);
#[cfg(not(feature = "embeddings"))]
struct Loaded(Mutex<()>);

impl LazyEmbedder {
    pub fn new(model: Option<EmbedModel>) -> Arc<Self> {
        Arc::new(Self { model, cell: OnceLock::new(), dimension: OnceLock::new(), header_error: Mutex::new(None) })
    }

    /// Whether an embedding model is configured and this build can run it.
    pub fn configured(&self) -> bool {
        cfg!(feature = "embeddings") && self.model.is_some()
    }

    /// Start loading now (on the caller's thread) so the first search does not pay for it.
    pub fn warm(&self) {
        if self.configured() {
            let _ = self.resolve();
        }
    }

    pub fn state(&self) -> EmbedderState {
        if !self.configured() {
            return EmbedderState::Disabled;
        }
        match self.cell.get() {
            None if self.error().is_some() => EmbedderState::Unavailable,
            None => EmbedderState::Loading,
            Some(Ok(_)) => EmbedderState::Ready,
            Some(Err(_)) => EmbedderState::Unavailable,
        }
    }

    pub fn error(&self) -> Option<String> {
        match self.cell.get() {
            Some(loaded) => loaded.as_ref().err().cloned(),
            None => self.header_error.lock().unwrap_or_else(|p| p.into_inner()).clone(),
        }
    }

    /// The model, loaded on first use. Loading is tried once, and not before the header can
    /// be read: a file that is missing or half written now may be there the next time.
    fn resolve(&self) -> Result<&Loaded, String> {
        let header = self.dimension();
        *self.header_error.lock().unwrap_or_else(|p| p.into_inner()) = header.clone().err();
        header?;
        self.cell.get_or_init(|| load(self.model.as_ref())).as_ref().map_err(Clone::clone)
    }

    /// The model's width, read from the GGUF header (no weights loaded).
    fn dimension(&self) -> Result<usize, String> {
        if let Some(dimension) = self.dimension.get() {
            return Ok(*dimension);
        }
        let model = self.model.as_ref().ok_or_else(|| "no embedding model configured".to_string())?;
        let dimension = read_dimension(model)?;
        Ok(*self.dimension.get_or_init(|| dimension))
    }
}

#[cfg(feature = "embeddings")]
fn load(model: Option<&EmbedModel>) -> Result<Loaded, String> {
    let model = model.ok_or_else(|| "no embedding model configured".to_string())?;
    bfi_runtime::Engine::load(&model.gguf)
        .map(|engine| Loaded(Mutex::new(engine)))
        .map_err(|e| format!("{e:#}"))
}

#[cfg(not(feature = "embeddings"))]
fn load(_: Option<&EmbedModel>) -> Result<Loaded, String> {
    Err("built without the embeddings feature".into())
}

#[cfg(feature = "embeddings")]
fn read_dimension(model: &EmbedModel) -> Result<usize, String> {
    let file = bfi_gguf::GgufFile::open(&model.gguf).map_err(|e| format!("{e:#}"))?;
    file.header()
        .arch_u64("embedding_length")
        .map(|n| n as usize)
        .filter(|n| *n > 0)
        .ok_or_else(|| "the GGUF names no embedding_length".to_string())
}

#[cfg(not(feature = "embeddings"))]
fn read_dimension(_: &EmbedModel) -> Result<usize, String> {
    Err("built without the embeddings feature".into())
}

/// The fingerprint of `model_id` at `dimension` under the engine's recipe.
#[cfg(feature = "embeddings")]
fn fingerprint_of(model_id: &str, dimension: usize) -> String {
    bf_index::embed::embedding_fingerprint(
        EMBED_VENDOR,
        model_id,
        bfi_models::EMBED_RECIPE_REVISION,
        dimension,
        bfi_models::EMBED_POOLING,
        bfi_models::EMBED_NORMALISED,
    )
}

#[cfg(not(feature = "embeddings"))]
fn fingerprint_of(_: &str, _: usize) -> String {
    String::new()
}

impl Embedder for LazyEmbedder {
    /// Empty while the model's width is unknown (nothing configured, or its file unreadable):
    /// the index then neither reads nor writes vectors.
    fn fingerprint(&self) -> String {
        match (&self.model, self.dimension()) {
            (Some(m), Ok(dim)) => fingerprint_of(&m.model_id, dim),
            _ => String::new(),
        }
    }

    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        match self.resolve() {
            #[cfg(feature = "embeddings")]
            Ok(loaded) => {
                let engine = loaded.0.lock().unwrap_or_else(|p| p.into_inner());
                texts.iter().map(|t| engine.embed(t)).collect()
            }
            #[cfg(not(feature = "embeddings"))]
            Ok(_) => Err(anyhow!("embedder unavailable: built without the embeddings feature")),
            Err(msg) => Err(anyhow!("embedder unavailable: {msg}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_model_is_what_the_launcher_names_and_nothing_else() {
        assert_eq!(EmbedModel::from_values(None, None), None);
        assert_eq!(EmbedModel::from_values(Some("/m.gguf".into()), None), None);
        assert_eq!(EmbedModel::from_values(None, Some("bonsai-4b-q1_0".into())), None);
        assert_eq!(EmbedModel::from_values(Some("  ".into()), Some("bonsai-4b-q1_0".into())), None);
        assert_eq!(
            EmbedModel::from_values(Some(" /m.gguf ".into()), Some("bonsai-4b-q1_0".into())),
            Some(EmbedModel { gguf: PathBuf::from("/m.gguf"), model_id: "bonsai-4b-q1_0".into() })
        );
    }

    #[test]
    fn with_no_model_the_embedder_is_disabled_and_its_fingerprint_is_empty() {
        let e = LazyEmbedder::new(None);
        assert!(!e.configured());
        assert_eq!(e.state(), EmbedderState::Disabled);
        assert_eq!(e.fingerprint(), "");
        e.warm();
        assert_eq!(e.state(), EmbedderState::Disabled);
        assert!(e.embed(&["x".into()]).unwrap_err().to_string().contains("embedder unavailable"));
    }

    #[cfg(feature = "embeddings")]
    #[test]
    fn a_missing_gguf_is_unavailable_with_its_reason_and_an_empty_fingerprint() {
        let e = LazyEmbedder::new(Some(EmbedModel { gguf: PathBuf::from("/definitely/not/here.gguf"), model_id: "bonsai-4b-q1_0".into() }));
        assert!(e.configured());
        assert_eq!(e.state(), EmbedderState::Loading);
        assert_eq!(e.fingerprint(), "");
        e.warm();
        assert_eq!(e.state(), EmbedderState::Unavailable);
        assert!(e.error().is_some());
    }

    #[cfg(feature = "embeddings")]
    #[test]
    fn the_fingerprint_is_the_canonical_one_for_the_recipe() {
        assert_eq!(fingerprint_of("bonsai-4b-q1_0", 2560), "emb1|bfi|bonsai-4b-q1_0|r2|2560|last-token|l2");
    }
}
