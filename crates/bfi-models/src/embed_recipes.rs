//! What differs between embedding models, one entry each.
//!
//! The same for all of them, and so code in [`crate::embed`]: the end token of the file's own
//! tokenizer after the text, the LAST token's state, L2. An entry is found by the GGUF header,
//! never by a file name or by what a host calls the model. What a host calls it is only checked
//! against that ([`EmbedRecipe::claimed_by`]).
//!
//! Revisions belong to the entry: a change to one model's recipe raises that entry's and no
//! other, so the vectors stored for the other models stay valid.
//!
//! An entry whose browser vectors are not the native ones names a revision for each build
//! ([`of_build`]), so the two are never mixed in one index.

use bfi_gguf::{lookup_type, ModelHeader, TYPE_Q8_0};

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
    /// The GGUF's `general.basename`, in any ASCII case, and `general.size_label`.
    header: (&'static str, &'static str),
    /// The width of the model's vectors, where a file that names another is not embedded with
    /// (`bfi_runtime::EmbedRefusal`). `None`: whichever the file names.
    pub width: Option<usize>,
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
        width: None,
        // Bonsai missed the r2 compatibility bound on ARM64. Keep browser and native
        // vectors separate even when the GGUF has no model-specific recipe.
        revision: of_build(WASM, "r4", "r4-web"),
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
        let basename = header.get_str("general.basename");
        let size = header.get_str("general.size_label");
        EMBED_RECIPES
            .iter()
            .find(|r| basename.is_some_and(|b| b.eq_ignore_ascii_case(r.header.0)) && size == Some(r.header.1))
            .unwrap_or(&Self::GENERAL)
    }

    /// The recipe that a host's id for a model claims: an entry's [`Self::model`], in any ASCII
    /// case, alone or followed by one of [`SUFFIX_SEPARATORS`] and more (a quantisation, a file
    /// extension), after any `owner/`. [`Self::GENERAL`] for every other id.
    pub fn claimed_by(model_id: &str) -> &'static Self {
        let name = model_id.rsplit('/').next().unwrap_or(model_id).as_bytes();
        EMBED_RECIPES
            .iter()
            .find(|r| {
                let model = r.model.as_bytes();
                name.get(..model.len()).is_some_and(|head| head.eq_ignore_ascii_case(model))
                    && name.get(model.len()).is_none_or(|&next| SUFFIX_SEPARATORS.contains(&char::from(next)))
            })
            .unwrap_or(&Self::GENERAL)
    }

    /// The quantisation that `model_id`, an id that [claims](Self::claimed_by) this recipe,
    /// names after the model's name, where it is not the one of [`Self::matrix_type`]. A part
    /// that names no quantisation (`GGUF`) says nothing, and `q8` is short for `Q8_0`.
    pub fn other_quantisation<'a>(&self, model_id: &'a str) -> Option<&'a str> {
        let needs = lookup_type(self.matrix_type?)?.name.to_ascii_lowercase();
        let name = model_id.rsplit('/').next().unwrap_or(model_id);
        let suffix = name.get(self.model.len()..)?;
        suffix.split(SUFFIX_SEPARATORS).find(|part| {
            let part_lower = part.to_ascii_lowercase();
            is_quantisation(&part_lower) && needs != part_lower && !needs.starts_with(&format!("{part_lower}_"))
        })
    }

    /// How many tokens of one input are read, end token included, by a host that can take
    /// `bound`: the model's own limit, or `bound` where that is smaller or there is none.
    pub fn input_limit(&self, bound: usize) -> usize {
        self.max_tokens.map_or(bound, |max| max.min(bound))
    }
}

/// What parts an id's model name from what follows it, and the parts of that from each other.
const SUFFIX_SEPARATORS: [char; 3] = ['-', ':', '.'];

/// Whether a lower-case part of a model's id names a type of weights: `q4_k_m`, `iq2_xs`,
/// `f16`, `bf16`, `fp16`, `int8` and the like.
fn is_quantisation(part: &str) -> bool {
    ["q", "iq", "tq", "f", "bf", "fp", "i", "int"]
        .iter()
        .any(|kind| part.strip_prefix(kind).is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit())))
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
        width: Some(1024),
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
    fn models_without_an_entry_including_bonsai_use_the_general_revision_of_this_host() {
        // As their files say: Bonsai 4B, the chat model of Qwen3-Embedding 0.6B's shape, a larger one.
        let bonsai = [("general.architecture", "qwen3"), ("general.name", "Bonsai-4B"), ("general.size_label", "4.0B")];
        let chat = [("general.architecture", "qwen3"), ("general.basename", "Qwen3"), ("general.size_label", "0.6B")];
        let larger = [("general.basename", "Qwen3-Embedding"), ("general.size_label", "4B")];
        for keys in [&[][..], &bonsai, &chat, &larger] {
            let recipe = EmbedRecipe::of(&header(keys));
            assert_eq!(recipe, &EmbedRecipe::GENERAL, "{keys:?}");
            assert_eq!((recipe.revision, recipe.nfc), (if WASM { "r4-web" } else { "r4" }, false));
            assert_eq!((recipe.rank_damping, recipe.vector_weight, recipe.min_vector_share), (60.0, 1.0, 0.0));
        }
    }

    #[test]
    fn the_recipe_of_qwen3_embedding_belongs_to_its_revision() {
        // When this fails because the vectors change, raise this entry's revision, not the others'.
        let of_file = header(&[("general.basename", "qwen3-embedding"), ("general.size_label", "0.6B")]);
        let recipe = EmbedRecipe::of(&of_file);
        let revision = if WASM { "r3-web" } else { "r3" };
        assert_eq!((recipe.model, recipe.revision, recipe.nfc), ("qwen3-embedding-0.6b", revision, true));
    }

    #[test]
    fn regression_a_basename_in_another_case_has_the_models_recipe() {
        // regression: "Qwen3-Embedding" got the general recipe.
        for basename in ["Qwen3-Embedding", "QWEN3-EMBEDDING"] {
            let of_file = header(&[("general.basename", basename), ("general.size_label", "0.6B")]);
            assert_eq!(EmbedRecipe::of(&of_file), &EMBED_RECIPES[0], "{basename}");
        }
    }

    #[test]
    fn an_id_claims_a_recipe_by_the_models_name_alone() {
        let qwen = &EMBED_RECIPES[0];
        for id in ["qwen3-embedding-0.6b", "Qwen3-Embedding-0.6B-Q8_0", "Qwen/Qwen3-Embedding-0.6B-GGUF"] {
            assert_eq!(EmbedRecipe::claimed_by(id), qwen, "{id}");
        }
        for id in ["", "bonsai-4b-q1_0", "qwen3-embedding-4b", "qwen3-embedding-0.6bx", "my-qwen3-embedding-0.6b"] {
            assert_eq!(EmbedRecipe::claimed_by(id), &EmbedRecipe::GENERAL, "{id}");
        }
    }

    #[test]
    fn regression_an_id_with_a_colon_or_a_dot_after_the_models_name_claims_its_recipe() {
        // regression: only `-` ended the name, so "…0.6b:q8_0" claimed no recipe.
        let qwen = &EMBED_RECIPES[0];
        for id in ["qwen3-embedding-0.6b:q8_0", "qwen3-embedding-0.6b.gguf", "Qwen/Qwen3-Embedding-0.6B:Q8_0"] {
            assert_eq!(EmbedRecipe::claimed_by(id), qwen, "{id}");
            assert_eq!(qwen.other_quantisation(id), None, "{id}");
        }
        assert_eq!(EmbedRecipe::claimed_by("qwen3-embedding-0.6bigger"), &EmbedRecipe::GENERAL);
    }

    #[test]
    fn regression_an_id_that_names_other_weights_than_the_recipes_is_told_apart() {
        // regression: "…-Q4_K_M" claimed the recipe of the Q8_0 file.
        let qwen = &EMBED_RECIPES[0];
        for (suffix, named) in [("-Q4_K_M", "Q4_K_M"), ("-f16", "f16"), ("-GGUF:F16", "F16"), ("-IQ2_XS.gguf", "IQ2_XS"), ("-bf16", "bf16")] {
            let id = format!("Qwen/Qwen3-Embedding-0.6B{suffix}");
            assert_eq!(qwen.other_quantisation(&id), Some(named), "{id}");
        }
        for suffix in ["", "-Q8_0", "-q8_0", "-q8", "-GGUF", "-Q8_0.gguf", "-v2"] {
            let id = format!("Qwen/Qwen3-Embedding-0.6B{suffix}");
            assert_eq!(qwen.other_quantisation(&id), None, "{id}");
        }
        assert_eq!(EmbedRecipe::GENERAL.other_quantisation("bonsai-4b-q1_0"), None);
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
