//! What differs between embedding models, one entry each.
//!
//! The same for all of them, and so code in [`crate::embed`]: the end token of the file's own
//! tokenizer after the text, the LAST token's state, L2. An entry is found by the GGUF header,
//! never by a file name or by what a host calls the model.
//!
//! Revisions belong to the entry: a change to one model's recipe raises that entry's and no
//! other, so the vectors stored for the other models stay valid.
//!
//! An entry whose browser vectors are not the native ones names a revision for each build
//! ([`of_build`]), so the two are never mixed in one index.

use bfi_gguf::{ModelHeader, TYPE_Q8_0};

use crate::embed::EMBED_RECIPE_REVISION;

/// Whether this is the browser's build (bfi-web).
const WASM: bool = cfg!(target_arch = "wasm32");

/// The revision a build advertises: `web` for the wasm one, `native` for every other.
const fn of_build(wasm: bool, native: &'static str, web: &'static str) -> &'static str {
    if wasm {
        web
    } else {
        native
    }
}

/// How one embedding model's vectors are made, and how its ranking is used.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbedRecipe {
    /// The model, without the quantisation: hosts find `support().embeddingModels` by it.
    /// Empty for [`Self::GENERAL`].
    pub model: &'static str,
    /// The GGUF's `general.basename` and `general.size_label`.
    header: (&'static str, &'static str),
    /// Labels the vectors in every store. Raise it with anything that changes them.
    pub revision: &'static str,
    /// Text is brought to Unicode NFC before it is split into tokens, as this model's own
    /// tokenizer does. A GGUF does not say so, so a file of the same model under another
    /// `general.basename` is read as it is written: its vectors differ for decomposed characters.
    pub nfc: bool,
    /// The end token the model was trained with, where a file that names another is not embedded
    /// with (`bfi_runtime::EmbedRefusal`). `None`: whichever the file names.
    pub end_token: Option<u32>,
    /// The GGML type every matrix of the file must have, by its tensor table, where a file of
    /// other weights is not embedded with (`bfi_runtime::EmbedRefusal`). Tensors of one
    /// dimension, the norms, do not count. `None`: any.
    pub matrix_type: Option<u32>,
    /// The longest input of this model in any host, end token included ([`Self::input_limit`]).
    /// `None`: the host's own bound alone.
    max_tokens: Option<usize>,
    /// How far the vector list counts beside the keyword list when an index fuses them
    /// (`bf_index::search::Fusion`): the damping, and the weight over the keyword list's.
    pub rank_damping: f32,
    pub vector_weight: f32,
    /// The share of an index's chunks that must have a vector before the list counts.
    pub min_vector_share: f32,
}

impl EmbedRecipe {
    /// Every model without an entry, Bonsai 4B among them.
    pub const GENERAL: Self = Self {
        model: "",
        header: ("", ""),
        revision: EMBED_RECIPE_REVISION,
        nfc: false,
        end_token: None,
        matrix_type: None,
        max_tokens: None,
        rank_damping: 60.0,
        vector_weight: 1.0,
        min_vector_share: 0.0,
    };

    /// The recipe of the model whose GGUF header this is.
    pub fn of(header: &ModelHeader) -> &'static Self {
        let of_file = (header.get_str("general.basename"), header.get_str("general.size_label"));
        EMBED_RECIPES.iter().find(|r| (Some(r.header.0), Some(r.header.1)) == of_file).unwrap_or(&Self::GENERAL)
    }

    /// How many tokens of one input are read, end token included, by a host that can take
    /// `bound`: the model's own limit, or `bound` where that is smaller or there is none.
    pub fn input_limit(&self, bound: usize) -> usize {
        self.max_tokens.map_or(bound, |max| max.min(bound))
    }
}

/// The models with a recipe of their own.
pub const EMBED_RECIPES: &[EmbedRecipe] = &[
    // `r3`: engines from before this entry embed the model too, call it `r2`, and leave the
    // text as it is. The weight and the damping were chosen on 150 questions about Rust and
    // TypeScript code and judged on 150 others: the first hit was right for 63 of those, for
    // 35 with equal weights. The questions were doc comments; none was a search for a name.
    // With vectors for a tenth of the chunks MRR@10 was 0.10 and for half of them 0.33, by
    // keywords alone 0.38, with three quarters 0.47 (all 300 questions): so not before those.
    // Those vectors were made by `bfi_runtime::Engine` before it cut at `max_tokens`; bfi-node
    // and bfi-web cut there already, which were 4 of the 6,624 chunks searched.
    // The model card's instruction before a query is left out: it did not add enough there.
    EmbedRecipe {
        model: "qwen3-embedding-0.6b",
        header: ("qwen3-embedding", "0.6B"),
        // `r3-web`: bfi-web's vectors miss the native ones by more than the parity limit
        // (bench/embed-hosts.mjs).
        revision: of_build(WASM, "r3", "r3-web"),
        nfc: true,
        // <|endoftext|>, as in the model's config.json. Its tokenizer_config.json names the chat's
        // <|im_end|>, so a conversion may too.
        end_token: Some(151_643),
        matrix_type: Some(TYPE_Q8_0),
        max_tokens: Some(1024),
        rank_damping: 10.0,
        vector_weight: 3.0,
        min_vector_share: 0.75,
    },
];

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use bfi_gguf::writer::write_gguf;
    use bfi_gguf::MetaValue;

    use super::*;

    fn header(keys: &[(&str, &str)]) -> ModelHeader {
        let meta: BTreeMap<String, MetaValue> =
            keys.iter().map(|(k, v)| (k.to_string(), MetaValue::String(v.to_string()))).collect();
        ModelHeader::from_bytes(&write_gguf(&meta, &[]).unwrap()).unwrap()
    }

    #[test]
    fn a_model_without_an_entry_has_the_recipe_it_always_had() {
        // As their files say: Bonsai 4B, the chat model of Qwen3-Embedding 0.6B's shape, a larger one.
        let bonsai = [("general.architecture", "qwen3"), ("general.name", "Bonsai-4B"), ("general.size_label", "4.0B")];
        let chat = [("general.architecture", "qwen3"), ("general.basename", "Qwen3"), ("general.size_label", "0.6B")];
        let larger = [("general.basename", "Qwen3-Embedding"), ("general.size_label", "4B")];
        for keys in [&[][..], &bonsai, &chat, &larger] {
            let recipe = EmbedRecipe::of(&header(keys));
            assert_eq!(recipe, &EmbedRecipe::GENERAL, "{keys:?}");
            assert_eq!((recipe.revision, recipe.nfc), ("r2", false));
            assert_eq!((recipe.rank_damping, recipe.vector_weight, recipe.min_vector_share), (60.0, 1.0, 0.0));
        }
    }

    #[test]
    fn the_recipe_of_qwen3_embedding_belongs_to_its_revision() {
        // When this fails because the vectors change, raise this entry's revision, not the others'.
        let of_file = header(&[("general.basename", "qwen3-embedding"), ("general.size_label", "0.6B")]);
        let recipe = EmbedRecipe::of(&of_file);
        assert_eq!((recipe.model, recipe.revision, recipe.nfc), ("qwen3-embedding-0.6b", "r3", true));
    }

    #[test]
    fn the_input_limit_is_the_models_own_or_a_smaller_bound() {
        let qwen = &EMBED_RECIPES[0];
        assert_eq!([32_768, 1025, 1024, 64].map(|bound| qwen.input_limit(bound)), [1024, 1024, 1024, 64]);
        assert_eq!([32_768, 64].map(|bound| EmbedRecipe::GENERAL.input_limit(bound)), [32_768, 64]);
    }

    #[test]
    fn the_wasm_build_takes_the_web_revision_and_every_other_the_native_one() {
        assert_eq!(of_build(false, "r3", "r3-web"), "r3");
        assert_eq!(of_build(true, "r3", "r3-web"), "r3-web");
    }

    #[test]
    fn every_entry_has_a_name_and_a_header_of_its_own() {
        for (i, a) in EMBED_RECIPES.iter().enumerate() {
            assert!(!a.model.is_empty() && !a.header.0.is_empty() && !a.header.1.is_empty(), "{a:?}");
            assert!(EMBED_RECIPES[..i].iter().all(|b| a.model != b.model && a.header != b.header), "{a:?}");
        }
    }
}
