//! What of a text is embedded, and with which files bfi does not embed at all.

use anyhow::Result;
use bfi_gguf::ModelHeader;
use bfi_models::{embed_input_ids, EmbedRecipe};

use super::ends::ends_a_turn;
use super::meta::eos_id;
use super::Tokenizer;

/// `LLAMA_POOLING_TYPE_LAST`, the one pooling of [`bfi_models::EMBED_POOLING`].
const POOLING_LAST: u64 = 3;

/// Why bfi does not embed with a file: by its header, its vectors would be read at a place the
/// model was not trained to be read at, and nothing would show it. Chat is not affected.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EmbedRefusal {
    #[error("embedding_refused: this file declares pooling type {}, and bfi makes a vector from the last token only (type {})", .0, POOLING_LAST)]
    Pooling(u64),
    /// Of a model with a recipe of its own, which names its end token.
    #[error("embedding_refused: this file names {}, and {model} is embedded with end token {needs}", .names.map_or("no end token".into(), |id| format!("end token {id}")))]
    OtherEndToken { model: &'static str, needs: u32, names: Option<u32> },
    #[error("embedding_refused: this file declares last-token pooling and names no end token to read the vector at")]
    NoEndToken,
    /// A guess: nothing in the file says that its end token is the wrong one.
    #[error("embedding_refused: this file is for embedding and names {piece} ({id}) as its end token. Embedding models normally end a text with another one: the file was probably converted with the settings of a chat model")]
    ChatEndToken { id: u32, piece: String },
}

impl EmbedRefusal {
    /// The one check, for every host. A file without `pooling_type` does not say that it is for
    /// embedding: unless its model has a recipe of its own, it is embedded as it always was.
    pub fn of(h: &ModelHeader) -> Option<Self> {
        let pooling = h.arch_u64("pooling_type");
        if let Some(other) = pooling.filter(|p| *p != POOLING_LAST) {
            return Some(Self::Pooling(other));
        }
        let (recipe, names) = (EmbedRecipe::of(h), eos_id(h));
        if let Some(needs) = recipe.end_token {
            return (names != Some(needs)).then_some(Self::OtherEndToken { model: recipe.model, needs, names });
        }
        pooling?;
        let Some(id) = names else { return Some(Self::NoEndToken) };
        let tokens = h.get("tokenizer.ggml.tokens")?.as_string_array()?;
        let piece = tokens.get(id as usize)?.to_string();
        ends_a_turn(&piece).then_some(Self::ChatEndToken { id, piece })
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

impl Tokenizer {
    /// How this model's file is embedded ([`EmbedRecipe::of`] its header).
    pub fn embed_recipe(&self) -> &'static EmbedRecipe {
        self.embed_recipe
    }

    /// `text` and the end token, in at most `max_tokens`. An [`EmbedRefusal`] for a file that
    /// bfi does not embed with. The end token is the one the file names, whatever its
    /// `add_eos_token` says: that key is about text to be continued.
    pub fn embed_input(&self, text: &str, max_tokens: usize) -> Result<EmbedInput> {
        if let Some(refusal) = &self.embed_refusal {
            return Err(refusal.clone().into());
        }
        let of_text = self.encode(text, false)?;
        let ids = embed_input_ids(&of_text, self.eos_id, max_tokens);
        let cut = of_text.len() + usize::from(self.eos_id.is_some()) - ids.len();
        Ok(EmbedInput { ids, cut })
    }
}
