//! The service's embedder: the ONE embedding model, loaded once, lazily, shared by every
//! workspace index.
//!
//! The model is whichever one the launcher names (Bonsai 4B, Qwen3-Embedding 0.6B, ...), run on
//! bfi's own engine (`bfi_runtime::Engine`): last-token pooling and L2 (`bfi_models::embed`),
//! the rest by the recipe its GGUF header selects (`bfi_models::EmbedRecipe`). Its GGUF is the
//! file the editor's model store already holds — the launcher names it with
//! `BF_CONTEXT_EMBED_GGUF` and the catalog's id for it with `BF_CONTEXT_EMBED_MODEL`, so
//! the model id is written in one place (builderforce-memory's declared chain) and never
//! here. An id that claims another recipe than the file's, or other weights than its recipe's,
//! is refused. With neither set, the file missing or refused, the index serves keyword +
//! structure and says why.
//!
//! The fingerprint is `bf_index::embed::embedding_fingerprint`, built from the id and, by the
//! GGUF header, the revision of the model's recipe and its width — known before the model loads,
//! because it keys the stored vectors. Loading the weights must not delay keyword search, so
//! indexes open with this handle immediately and it resolves the real model on first use.

use anyhow::{anyhow, Result};
use bf_index::search::Fusion;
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
    /// What the model's header says, once it could be read; a failure is tried again.
    header: OnceLock<Header>,
    /// Why the header could not be read when the model was last wanted.
    header_error: Mutex<Option<String>>,
}

/// What is known of the model before its weights are loaded.
#[derive(Debug, Clone, Copy)]
struct Header {
    dimension: usize,
    revision: &'static str,
    fusion: Fusion,
}

#[cfg(feature = "embeddings")]
struct Loaded(Mutex<bfi_runtime::Engine>);
#[cfg(not(feature = "embeddings"))]
struct Loaded(Mutex<()>);

impl LazyEmbedder {
    pub fn new(model: Option<EmbedModel>) -> Arc<Self> {
        Arc::new(Self { model, cell: OnceLock::new(), header: OnceLock::new(), header_error: Mutex::new(None) })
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

    /// What a search without the model says of itself: a model is named and cannot be used. Its
    /// file is looked at again, so the notice goes when the file is there.
    pub fn notice(&self) -> Option<String> {
        if !self.configured() {
            return None;
        }
        let error = match self.cell.get() {
            Some(loaded) => loaded.as_ref().err().cloned(),
            None => self.header().err(),
        }?;
        Some(format!("searched by keywords only: the embedding model cannot be used: {error}"))
    }

    /// The model, loaded on first use. Loading is tried once, and not before the header can
    /// be read: a file that is missing or half written now may be there the next time.
    fn resolve(&self) -> Result<&Loaded, String> {
        let header = self.header();
        *self.header_error.lock().unwrap_or_else(|p| p.into_inner()) = header.clone().err();
        header?;
        self.cell.get_or_init(|| load(self.model.as_ref())).as_ref().map_err(Clone::clone)
    }

    /// The model's header, read from the GGUF (no weights loaded).
    fn header(&self) -> Result<Header, String> {
        if let Some(header) = self.header.get() {
            return Ok(*header);
        }
        let model = self.model.as_ref().ok_or_else(|| "no embedding model configured".to_string())?;
        let header = read_header(model)?;
        Ok(*self.header.get_or_init(|| header))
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
fn read_header(model: &EmbedModel) -> Result<Header, String> {
    let file = bfi_gguf::GgufFile::open(&model.gguf).map_err(|e| format!("{e:#}"))?;
    if let Some(refusal) = bfi_runtime::EmbedRefusal::of(file.header()) {
        return Err(refusal.to_string());
    }
    let dimension = file
        .header()
        .arch_u64("embedding_length")
        .map(|n| n as usize)
        .filter(|n| *n > 0)
        .ok_or_else(|| "the GGUF names no embedding_length".to_string())?;
    let recipe = bfi_models::EmbedRecipe::of(file.header());
    if let Some(mismatch) = mismatch(recipe, &model.model_id) {
        return Err(mismatch);
    }
    let fusion = Fusion { k: recipe.rank_damping, vector_weight: recipe.vector_weight, min_share: recipe.min_vector_share };
    Ok(Header { dimension, revision: recipe.revision, fusion })
}

#[cfg(not(feature = "embeddings"))]
fn read_header(_: &EmbedModel) -> Result<Header, String> {
    Err("built without the embeddings feature".into())
}

/// Why a file with `recipe` is not embedded with under `model_id`: the fingerprint would name
/// vectors as something they are not. What is wrong with the file itself is
/// `bfi_runtime::EmbedRefusal`'s to say.
#[cfg(feature = "embeddings")]
fn mismatch(recipe: &bfi_models::EmbedRecipe, model_id: &str) -> Option<String> {
    let claimed = bfi_models::EmbedRecipe::claimed_by(model_id);
    if claimed != recipe {
        return Some(if recipe.model.is_empty() {
            format!("{EMBED_MODEL_ENV} {model_id:?} claims {}, which the GGUF header does not name", claimed.model)
        } else {
            format!(
                "{EMBED_MODEL_ENV} {model_id:?} contradicts the GGUF header, which names {}: set a matching model id (that name, with or without owner/ before it and a quantisation after it)",
                recipe.model
            )
        });
    }
    let other = recipe.other_quantisation(model_id)?;
    Some(format!("{EMBED_MODEL_ENV} {model_id:?} names {other} weights, which {} is not embedded with: set a matching model id", recipe.model))
}

/// What is said of input `input` of an [`Embedder::embed`] call when `cut` tokens of it are not
/// in its vector.
#[cfg(feature = "embeddings")]
fn cut_report(input: usize, cut: usize) -> Option<String> {
    (cut > 0).then(|| format!("embedding input {input} was cut: cut_tokens {cut}"))
}

/// The fingerprint of `model_id` at `dimension` under the recipe with that revision.
#[cfg(feature = "embeddings")]
fn fingerprint_of(model_id: &str, revision: &str, dimension: usize) -> String {
    bf_index::embed::embedding_fingerprint(
        EMBED_VENDOR,
        model_id,
        revision,
        dimension,
        bfi_models::EMBED_POOLING,
        bfi_models::EMBED_NORMALISED,
    )
}

#[cfg(not(feature = "embeddings"))]
fn fingerprint_of(_: &str, _: &str, _: usize) -> String {
    String::new()
}

impl Embedder for LazyEmbedder {
    /// Empty while the model's header is unknown (nothing configured, or its file unreadable):
    /// the index then neither reads nor writes vectors.
    fn fingerprint(&self) -> String {
        match (&self.model, self.header()) {
            (Some(m), Ok(h)) => fingerprint_of(&m.model_id, h.revision, h.dimension),
            _ => String::new(),
        }
    }

    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        match self.resolve() {
            #[cfg(feature = "embeddings")]
            Ok(loaded) => {
                let engine = loaded.0.lock().unwrap_or_else(|p| p.into_inner());
                texts
                    .iter()
                    .enumerate()
                    .map(|(input, text)| {
                        let (vector, read) = engine.embed_counted_cut(text)?;
                        if let Some(report) = cut_report(input, read.cut) {
                            eprintln!("bf-context: {report}");
                        }
                        Ok(vector)
                    })
                    .collect()
            }
            #[cfg(not(feature = "embeddings"))]
            Ok(_) => Err(anyhow!("embedder unavailable: built without the embeddings feature")),
            Err(msg) => Err(anyhow!("embedder unavailable: {msg}")),
        }
    }

    fn fusion(&self) -> Fusion {
        self.header().map_or(Fusion::EQUAL, |h| h.fusion)
    }
}

#[cfg(test)]
mod tests;
