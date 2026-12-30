//! What of a text is embedded, and with which files bfi does not embed at all.

use anyhow::Result;
use bfi_gguf::{lookup_type, MetaValue, ModelHeader};
use bfi_models::{embed_input_ids, EmbedRecipe};
use serde_json::{json, Value};

use super::ends::ends_a_turn;
use super::meta::{describe_value, eos_id, whole_number, EOS_KEY};
use super::Tokenizer;

/// `LLAMA_POOLING_TYPE_LAST`, the one pooling of [`bfi_models::EMBED_POOLING`].
const POOLING_LAST: u64 = 3;

/// Why bfi does not embed with a file: by its header, its vectors would be read at a place the
/// model was not trained to be read at, or computed from matrices of another type than its
/// model is embedded with, or of another width than its model's, and nothing would show it.
/// Chat is not affected.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EmbedRefusal {
    #[error("embedding_refused: this file declares pooling type {}, and bfi makes a vector from the last token only (type {})", .0, POOLING_LAST)]
    Pooling(u64),
    /// `pooling_type` is there and is no pooling type at all: negative, or not an integer.
    #[error("embedding_refused: this file's pooling_type is {}, not a pooling type, and bfi makes a vector from the last token only (type {})", .0, POOLING_LAST)]
    MalformedPooling(String),
    /// The end token the file names is no token of its vocabulary.
    #[error("embedding_refused: this file's end token id is {named}, and its vocabulary holds {vocabulary} tokens")]
    EndTokenOutsideVocabulary { named: String, vocabulary: usize },
    /// Of a model with a recipe of its own, which names its end token.
    #[error("embedding_refused: this file names {}, and {model} is embedded with end token {needs}", .names.map_or("no end token".into(), |id| format!("end token {id}")))]
    OtherEndToken { model: &'static str, needs: u32, names: Option<u32> },
    #[error("embedding_refused: this file declares last-token pooling and names no end token to read the vector at")]
    NoEndToken,
    /// A guess: nothing in the file says that its end token is the wrong one.
    #[error("embedding_refused: this file is for embedding and names {piece} ({id}) as its end token. Embedding models normally end a text with another one: the file was probably converted with the settings of a chat model")]
    ChatEndToken { id: u32, piece: String },
    /// Of a model with a recipe of its own, which names the type of its matrices. `found` is
    /// the first matrix of another type, `None` for a file without any matrix.
    #[error("embedding_refused: {}, and {model} is embedded with {} matrices only", describe_matrix(.found), type_name(.needs.to_owned()))]
    OtherMatrixType { model: &'static str, needs: u32, found: Option<(String, u32)> },
    /// Of a model with a recipe of its own, which names the width of its vectors.
    #[error("embedding_refused: this file's embedding_length is {found}, and {model} has vectors {needs} wide")]
    OtherWidth { model: &'static str, needs: usize, found: u64 },
}

fn type_name(id: u32) -> String {
    lookup_type(id).map_or_else(|| format!("type {id}"), |ty| ty.name.into())
}

fn describe_matrix(found: &Option<(String, u32)>) -> String {
    match found {
        Some((tensor, id)) => format!("this file's matrix {tensor} is {}", type_name(*id)),
        None => "this file holds no matrix".into(),
    }
}

impl EmbedRefusal {
    /// The one check, for every host. A file without `pooling_type` does not say that it is for
    /// embedding: unless its model has a recipe of its own, it is embedded as it always was.
    pub fn of(h: &ModelHeader) -> Option<Self> {
        let recipe = EmbedRecipe::of(h);
        // In this order: a file wrong in several ways is refused for its pooling or end token,
        // then for its matrices, then for its width.
        Self::of_reading(h, recipe).or_else(|| Self::of_weights(h, recipe)).or_else(|| Self::of_width(h, recipe))
    }

    /// Whether the file says that it is for embedding: it declares a pooling, or its model has
    /// a recipe of its own.
    pub(crate) fn concerns(h: &ModelHeader) -> bool {
        h.arch_value("pooling_type").is_some() || EmbedRecipe::of(h) != &EmbedRecipe::GENERAL
    }

    /// Where the vector would be read: the pooling and the end token.
    fn of_reading(h: &ModelHeader, recipe: &EmbedRecipe) -> Option<Self> {
        let declared = match Self::declares_last_token(h) {
            Ok(declared) => declared,
            Err(refusal) => return Some(refusal),
        };
        let names = match Self::end_token_of(h) {
            Ok(names) => names,
            Err(refusal) => return Some(refusal),
        };
        if let Some(needs) = recipe.end_token {
            return (names != Some(needs)).then_some(Self::OtherEndToken { model: recipe.model, needs, names });
        }
        if !declared {
            return None;
        }
        let Some(id) = names else { return Some(Self::NoEndToken) };
        let tokens = h.get("tokenizer.ggml.tokens")?.as_string_array()?;
        let piece = tokens.get(id as usize)?.to_string();
        ends_a_turn(&piece).then_some(Self::ChatEndToken { id, piece })
    }

    /// Whether the file says that it pools the last token; a refusal if it says anything else.
    fn declares_last_token(h: &ModelHeader) -> Result<bool, Self> {
        let Some(value) = h.arch_value("pooling_type") else { return Ok(false) };
        match whole_number(value) {
            Some(POOLING_LAST) => Ok(true),
            Some(other) => Err(Self::Pooling(other)),
            None => Err(Self::MalformedPooling(describe_value(value))),
        }
    }

    /// The end token the file names ([`eos_id`]), which must be a token of its vocabulary,
    /// whether or not the file says that it is for embedding: it is fed to the model.
    fn end_token_of(h: &ModelHeader) -> Result<Option<u32>, Self> {
        let Some(value) = h.get(EOS_KEY).cloned().or_else(|| eos_id(h).map(MetaValue::U32)) else { return Ok(None) };
        let vocabulary = match h.get("tokenizer.ggml.tokens") {
            Some(MetaValue::Array(tokens)) => tokens.len(),
            _ => 0,
        };
        let id = whole_number(&value).and_then(|id| u32::try_from(id).ok()).filter(|id| (*id as usize) < vocabulary);
        id.map(Some).ok_or_else(|| Self::EndTokenOutsideVocabulary { named: describe_value(&value), vocabulary })
    }

    /// What the vector would be computed from, by the tensor table alone: `general.file_type`
    /// and file names say what a file is meant to hold, not what it holds.
    fn of_weights(h: &ModelHeader, recipe: &EmbedRecipe) -> Option<Self> {
        let needs = recipe.matrix_type?;
        let mut matrices = h.tensors.iter().filter(|t| t.dims.len() > 1).peekable();
        let found = match matrices.peek() {
            None => None,
            Some(_) => {
                let other = matrices.find(|t| t.ggml_type != needs)?;
                Some((other.name.clone(), other.ggml_type))
            }
        };
        Some(Self::OtherMatrixType { model: recipe.model, needs, found })
    }

    /// How wide the vector would be, where the header says: a header without
    /// `embedding_length` names no other width.
    fn of_width(h: &ModelHeader, recipe: &EmbedRecipe) -> Option<Self> {
        let needs = recipe.width?;
        let found = h.arch_u64("embedding_length")?;
        (found != needs as u64).then_some(Self::OtherWidth { model: recipe.model, needs, found })
    }

    /// The refusal in an error's chain.
    pub fn in_chain(e: &anyhow::Error) -> Option<&Self> {
        e.chain().find_map(|cause| cause.downcast_ref())
    }
}

/// A text as the model reads it to embed it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedInput {
    /// The end token included.
    pub ids: Vec<u32>,
    /// How many tokens at the end of the text are not in `ids`.
    pub cut: usize,
}

/// Say in an OpenAI `embeddings` response which inputs were cut: `cut_tokens` of entry `i` is
/// `cut[i]`, the tokens its vector leaves out. Nothing is added for an input read whole.
pub fn mark_cut(response: &mut Value, cut: &[usize]) {
    for (i, tokens) in cut.iter().enumerate().filter(|(_, tokens)| **tokens > 0) {
        response["data"][i]["cut_tokens"] = json!(tokens);
    }
}

impl Tokenizer {
    /// How this model's file is embedded ([`EmbedRecipe::of`] its header).
    pub fn embed_recipe(&self) -> &'static EmbedRecipe {
        self.embed_recipe
    }

    /// `text` and the end token, in at most `bound` tokens, fewer where the model's recipe says
    /// so ([`EmbedRecipe::input_limit`]). An [`EmbedRefusal`] for a file that bfi does not embed
    /// with. The end token is the one the file names, whatever its
    /// `add_eos_token` says: that key is about text to be continued.
    pub fn embed_input(&self, text: &str, bound: usize) -> Result<EmbedInput> {
        if let Some(refusal) = &self.embed_refusal {
            return Err(refusal.clone().into());
        }
        let of_text = self.encode(text, false)?;
        let ids = embed_input_ids(&of_text, self.eos_id, self.embed_recipe.input_limit(bound));
        let cut = of_text.len() + usize::from(self.eos_id.is_some()) - ids.len();
        Ok(EmbedInput { ids, cut })
    }
}
