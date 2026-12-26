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
//! The fingerprint is `bf_index::embed::embedding_fingerprint`, built from the id and, by the
//! GGUF header, the revision of the model's recipe (`bfi_models::EmbedRecipe`) and its width — known before the model loads,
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
    let fusion = Fusion { k: recipe.rank_damping, vector_weight: recipe.vector_weight, min_share: recipe.min_vector_share };
    Ok(Header { dimension, revision: recipe.revision, fusion })
}

#[cfg(not(feature = "embeddings"))]
fn read_header(_: &EmbedModel) -> Result<Header, String> {
    Err("built without the embeddings feature".into())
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
        assert_eq!(fingerprint_of("bonsai-4b-q1_0", bfi_models::EmbedRecipe::GENERAL.revision, 2560), "emb1|bfi|bonsai-4b-q1_0|r2|2560|last-token|l2");
    }

    #[cfg(feature = "embeddings")]
    #[test]
    fn only_a_cut_input_is_reported_with_its_cut_tokens() {
        assert_eq!(cut_report(3, 0), None);
        assert_eq!(cut_report(3, 977).unwrap(), "embedding input 3 was cut: cut_tokens 977");
    }

    #[cfg(feature = "embeddings")]
    const QWEN: [(&str, &str); 2] = [("general.basename", "qwen3-embedding"), ("general.size_label", "0.6B")];

    /// A GGUF to read the header of: `keys`, a width, an end token and one Q8_0 matrix.
    #[cfg(feature = "embeddings")]
    fn header_only(dir: &std::path::Path, keys: &[(&str, &str)], width: u32, end_token: u32, model_id: &str) -> Arc<LazyEmbedder> {
        header_of_type(dir, keys, width, end_token, model_id, bfi_gguf::TYPE_Q8_0)
    }

    /// [`header_only`] with its matrix of GGML type `type_id`.
    #[cfg(feature = "embeddings")]
    fn header_of_type(dir: &std::path::Path, keys: &[(&str, &str)], width: u32, end_token: u32, model_id: &str, type_id: u32) -> Arc<LazyEmbedder> {
        use bfi_gguf::MetaValue;
        let mut meta: std::collections::BTreeMap<String, MetaValue> =
            keys.iter().map(|(k, v)| (k.to_string(), MetaValue::String(v.to_string()))).collect();
        meta.insert("general.architecture".into(), MetaValue::String("qwen3".into()));
        meta.insert("qwen3.embedding_length".into(), MetaValue::U32(width));
        meta.insert("tokenizer.ggml.eos_token_id".into(), MetaValue::U32(end_token));
        let gguf = dir.join(format!("{model_id}.gguf"));
        let ty = bfi_gguf::lookup_type(type_id).unwrap();
        let data = vec![0; ty.bytes_for_elems(32).unwrap() as usize];
        let matrix = bfi_gguf::writer::TensorWrite { name: "token_embd.weight".into(), dims: vec![32, 1], ty, data };
        std::fs::write(&gguf, bfi_gguf::writer::write_gguf(&meta, &[matrix]).unwrap()).unwrap();
        LazyEmbedder::new(Some(EmbedModel { gguf, model_id: model_id.into() }))
    }

    #[cfg(feature = "embeddings")]
    #[test]
    fn regression_a_model_brings_its_own_revision_and_weights() {
        // regression: one revision and equal weights stood for every model, so a recipe of one
        // model's own would have made the others' indexes stale and changed their ranking.
        let dir = tempfile::tempdir().unwrap();
        let qwen = header_only(dir.path(), &QWEN, 1024, 151_643, "qwen3-embedding-0.6b-q8_0");
        assert_eq!(qwen.fingerprint(), "emb1|bfi|qwen3-embedding-0.6b-q8_0|r3|1024|last-token|l2");
        assert_eq!(qwen.fusion(), Fusion { k: 10.0, vector_weight: 3.0, min_share: 0.75 });

        let bonsai = header_only(dir.path(), &[("general.name", "Bonsai-4B")], 2560, 151_645, "bonsai-4b-q1_0");
        assert_eq!(bonsai.fingerprint(), "emb1|bfi|bonsai-4b-q1_0|r2|2560|last-token|l2");
        assert_eq!(bonsai.fusion(), Fusion::EQUAL);
    }

    #[cfg(feature = "embeddings")]
    #[test]
    fn regression_a_file_with_another_end_token_leaves_the_search_to_keywords_and_says_why() {
        // regression: its vectors were stored as the model's own.
        let dir = tempfile::tempdir().unwrap();
        let wrong = header_only(dir.path(), &QWEN, 1024, 151_645, "qwen3-embedding-0.6b-q8_0");
        assert_eq!(wrong.fingerprint(), "", "no vectors are read or written");
        let notice = wrong.notice().unwrap();
        assert!(notice.contains("embedding_refused: ") && notice.contains("151645"), "{notice}");
    }

    #[cfg(feature = "embeddings")]
    #[test]
    fn regression_a_file_with_another_matrix_type_leaves_the_search_to_keywords_and_says_why() {
        // regression: an F16 conversion's vectors were stored as the Q8_0 file's.
        let dir = tempfile::tempdir().unwrap();
        let wrong = header_of_type(dir.path(), &QWEN, 1024, 151_643, "qwen3-embedding-0.6b-f16", bfi_gguf::TYPE_F16);
        assert_eq!(wrong.fingerprint(), "", "no vectors are read or written");
        let notice = wrong.notice().unwrap();
        let f16 = bfi_gguf::lookup_type(bfi_gguf::TYPE_F16).unwrap().name;
        assert!(notice.contains("embedding_refused: ") && notice.contains(f16), "{notice}");
    }
}
