//! The embedding recipe, written once.
//!
//! Text becomes one vector by the Qwen3-Embedding convention: the input's tokens, then the
//! model's end-of-sequence token; the hidden state of that LAST token after the output
//! norm is the vector, L2-normalised. Every consumer (the native `bfi serve`, `bf-context`'s
//! index, `bfi-node`, `bfi-web`) reaches it through [`Model::embed_last`] and
//! [`embed_ids`] — none pools on its own.
//!
//! The recipe has a revision. Anything that changes the vector for the same text (the
//! pooling, the end token, the norm) bumps [`EMBED_RECIPE_REVISION`], and the TypeScript
//! fingerprint (`embedderChain.ts` in builderforce-memory) bumps its own `revision` with it,
//! so a store of the old vectors reads as stale.

use anyhow::{ensure, Result};

use crate::arch::Model;
use crate::state::SeqState;

/// The recipe's revision. Mirrors the `revision` of the declared Bonsai link in
/// builderforce-memory's `EMBEDDER_CHAIN`.
pub const EMBED_RECIPE_REVISION: &str = "r1";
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
    ensure!(!ids.is_empty(), "embed: empty token list");
    state.rewind_or_clear(0);
    let pos: Vec<i32> = (0..ids.len() as i32).collect();
    model.embed_last(ids, &pos, state)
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
