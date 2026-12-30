//! The embedding recipe, written once.
//!
//! Text becomes one vector by the Qwen3-Embedding convention: the input's tokens, then the
//! model's end-of-sequence token; the hidden state of that LAST token after the output
//! norm is the vector, L2-normalised. Every consumer (the native `bfi serve`, `bf-context`'s
//! index, `bfi-node`, `bfi-web`) reaches it through [`Model::embed_last`] and
//! [`embed_ids`] — none pools on its own.
//!
//! What a single model needs besides is its entry in [`crate::EMBED_RECIPES`], with a revision
//! of its own. Every other model has [`EMBED_RECIPE_REVISION`]. Anything that changes the
//! vector for the same text (the pooling, the end token, the norm, how a model's positions
//! are rotated) bumps the revision of the models it changes, and the TypeScript fingerprint (`embedderChain.ts` in
//! builderforce-memory) bumps its own `revision` with it, so a store of the old vectors
//! reads as stale.

use anyhow::{ensure, Result};

use crate::arch::Model;
use crate::passes::in_passes;
use crate::state::SeqState;

/// The revision of a model without an entry in [`crate::EMBED_RECIPES`], including Bonsai.
///
/// - `r2`: a model's RoPE scaling is applied (Bonsai asks for YaRN). `r1` ignored it.
/// - `r4` (native), `r4-web` (browser): changed CPU attention put Bonsai outside the
///   compatibility bound. Qwen3-Embedding 0.6B keeps its separate `r3` and `r3-web`.
pub const EMBED_RECIPE_REVISION: &str = crate::EmbedRecipe::GENERAL.revision;
/// How the per-token states become one vector.
pub const EMBED_POOLING: &str = "last-token";
/// Whether [`Model::embed_last`] returns unit vectors.
pub const EMBED_NORMALISED: bool = true;

/// Scale `v` to unit length in place. A zero (or non-finite-length) vector is left as it is.
pub fn l2_normalise(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm.is_finite() && norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// The ids to embed for `text_ids`: the tokens, then `eos` when the tokenizer has one,
/// truncated so the whole input fits `max_tokens` (the tail is cut, the end token kept).
pub fn embed_input_ids(text_ids: &[u32], eos: Option<u32>, max_tokens: usize) -> Vec<u32> {
    let reserve = usize::from(eos.is_some());
    let keep = max_tokens.saturating_sub(reserve).min(text_ids.len());
    let mut ids = text_ids[..keep].to_vec();
    if let Some(eos) = eos {
        ids.push(eos);
    }
    ids
}

/// One vector for `ids` on a FRESH sequence: `state` is emptied first, its recurrent part
/// included, so the result never depends on what was cached before.
pub fn embed_ids(model: &dyn Model, ids: &[u32], state: &mut SeqState) -> Result<Vec<f32>> {
    embed_in_passes(model, ids, state, usize::MAX, |_, _| ())
}

/// [`embed_ids`] in passes of at most `most` tokens, each told to `before` ([`in_passes`]).
///
/// Only a vector of the last token can be made this way, from a model whose tokens see none
/// after them. Every model here is one: a file that pools otherwise is refused. A model without
/// a causal mask, or a pool over all tokens, must be computed in ONE pass.
pub fn embed_in_passes(
    model: &dyn Model,
    ids: &[u32],
    state: &mut SeqState,
    most: usize,
    before: impl FnMut(usize, usize),
) -> Result<Vec<f32>> {
    ensure!(!ids.is_empty(), "embed: empty token list");
    state.rewind_or_clear(0);
    // One without an embedding pass refuses before it computes anything.
    let most = if model.embeds() { most } else { usize::MAX };
    in_passes(model, ids, state, most, before, |tokens, pos, state| model.embed_last(tokens, pos, state))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_normalise_makes_a_unit_vector() {
        let mut v = vec![3.0, 4.0];
        l2_normalise(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let len: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((len - 1.0).abs() < 1e-6);
    }

    #[test]
    fn l2_normalise_leaves_a_zero_vector_alone() {
        let mut v = vec![0.0, 0.0, 0.0];
        l2_normalise(&mut v);
        assert_eq!(v, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn regression_the_rope_recipe_belongs_to_the_revision() {
        // regression: r1 vectors were made with the YaRN keys ignored. A change to what a
        // model rotates by changes every vector, so it needs a new revision: when this
        // fails, bump EMBED_RECIPE_REVISION and write the new recipe here.
        use crate::rope_scaling::tests::{bonsai, gguf};
        let mut keys = bonsai();
        keys.push(("rope.freq_base", bfi_gguf::MetaValue::F32(5_000_000.0)));
        let rope = crate::qwen3::dense_config(gguf("qwen3", &keys, &[]).header()).unwrap().rope();
        // The header of Bonsai 4B, the default embedder: 5e6^(-i/64), a quarter of it from pair 30 on,
        // and (2/3 + 1/3 / 4) of it at pair 20, a third of the way from 15 to 30.
        let inv = rope.pairs(128).inv_freq();
        let recipe = (EMBED_RECIPE_REVISION, [0, 15, 20, 30, 63].map(|i| inv[i]), rope.magnitude());
        let yarn = [1.0, 0.026_910_942, 0.006_048_297, 0.000_181_049_7, 6.362_699e-8];
        let near = |a: f32, b: f32| (a / b - 1.0).abs() < 2e-6;
        assert_eq!(recipe.0, if cfg!(target_arch = "wasm32") { "r4-web" } else { "r4" });
        assert!(recipe.1.iter().zip(yarn).all(|(&a, b)| near(a, b)) && near(recipe.2, 1.138_629_4), "{recipe:?}");
    }

    #[test]
    fn the_pooling_the_end_token_and_the_norm_belong_to_the_revision() {
        // When this fails, bump EMBED_RECIPE_REVISION and write the new recipe here.
        let revision = if cfg!(target_arch = "wasm32") { "r4-web" } else { "r4" };
        assert_eq!((EMBED_RECIPE_REVISION, EMBED_POOLING, EMBED_NORMALISED), (revision, "last-token", true));
        let ids = embed_input_ids(&[1, 5], Some(9), 32);
        assert_eq!(ids, [1, 5, 9], "one end token, no begin token");

        let file = bfi_gguf::GgufFile::from_bytes("toy.gguf", crate::test_fixtures::bonsai_toy_f32(true)).unwrap();
        let model = crate::load_model(&file, std::sync::Arc::new(bfi_core::CpuBackend)).unwrap();
        let mut state = SeqState::allocate(&model.state_layout());
        let v = embed_ids(model.as_ref(), &ids, &mut state).unwrap();
        let length = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((length(&v) - 1.0).abs() < 1e-5, "{}", length(&v));

        // A tied head multiplies the last token's state after the output norm by the token
        // table, so the table times the vector is that token's logits, but for the length.
        state.rewind_or_clear(0);
        let mut logits = model.forward(&ids, &[0, 1, 2], &mut state).unwrap().as_slice().to_vec();
        let table = file.dequant_f32("token_embd.weight").unwrap();
        let mut scores: Vec<f32> =
            table.chunks(v.len()).map(|row| row.iter().zip(&v).map(|(a, b)| a * b).sum()).collect();
        l2_normalise(&mut logits);
        l2_normalise(&mut scores);
        assert_eq!(scores.len(), logits.len());
        assert!(scores.iter().zip(&logits).all(|(a, b)| (a - b).abs() < 1e-4), "{scores:?} {logits:?}");
    }

    #[test]
    fn input_ids_end_with_the_end_token() {
        assert_eq!(embed_input_ids(&[1, 2, 3], Some(9), 16), vec![1, 2, 3, 9]);
        assert_eq!(embed_input_ids(&[1, 2, 3], None, 16), vec![1, 2, 3]);
    }

    #[test]
    fn input_ids_cut_the_tail_and_keep_the_end_token() {
        assert_eq!(embed_input_ids(&[1, 2, 3, 4, 5], Some(9), 3), vec![1, 2, 9]);
        assert_eq!(embed_input_ids(&[1, 2, 3, 4, 5], None, 3), vec![1, 2, 3]);
        assert_eq!(embed_input_ids(&[], Some(9), 3), vec![9]);
        assert_eq!(embed_input_ids(&[1], Some(9), 0), vec![9]);
    }
}
