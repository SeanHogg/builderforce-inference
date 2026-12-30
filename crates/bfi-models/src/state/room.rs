//! How many rows a host state's K/V has room for: one for each token it holds and a few ahead, and
//! never one for each token of the model's context. A context of 131,072 tokens can take 46 GiB,
//! and Windows counts all that a program asks for, written or not.
//!
//! The rows are a tensor's leading dimension, so to make room is to copy the used ones into a
//! longer tensor. The model's context is the limit on a sequence; a tensor's length is not.

use anyhow::Context;

use super::host::HostState;
use super::kept::{cut, grown};
use super::SeqState;
use crate::kv_cache;

/// The fewest rows ahead of the tokens.
const FEWEST_AHEAD: usize = 256;
/// One more row ahead for this many tokens, once that is more than the fewest.
const TOKENS_PER_ROW_AHEAD: usize = 8;

/// The rows a state of `tokens` tokens has in a context of `n_ctx`: theirs and [`FEWEST_AHEAD`],
/// or an eighth more than theirs. A sequence that grows token by token so copies each of its rows
/// 8 times at the most, on average, and has at the most an eighth too many once it is long.
pub fn kv_rows(tokens: usize, n_ctx: usize) -> usize {
    tokens.saturating_add(FEWEST_AHEAD.max(tokens / TOKENS_PER_ROW_AHEAD)).min(n_ctx)
}

impl SeqState {
    /// Room for `more` tokens in a context of `n_ctx`, which has them. A pass asks for it before
    /// it writes anything. An error when the memory cannot be had, and the state is then as it was.
    pub fn make_room(&mut self, more: usize, n_ctx: usize) -> anyhow::Result<()> {
        let held = self.n;
        self.host_mut()?.make_room(held, held + more, n_ctx)
    }
}

impl HostState {
    /// Room for `tokens` tokens, of which the first `held` are here. One tensor after another: the
    /// old rows and the new exist together for one of them only.
    fn make_room(&mut self, held: usize, tokens: usize, n_ctx: usize) -> anyhow::Result<()> {
        let rows = kv_rows(tokens, n_ctx);
        for layer in 0..self.k.len() {
            let had = self.k[layer].shape.first().copied().unwrap_or(0);
            if had >= tokens || !self.has_cache(layer) {
                continue;
            }
            let refused = |bytes: u64| format!("{tokens} tokens need {bytes} bytes of sequence state, which cannot be allocated: use a shorter prompt or answer");
            self.k[layer] = grown(&self.k[layer], held, rows).with_context(|| refused(self.cache_bytes(rows)))?;
            let Some(values) = self.v.get(layer) else { continue };
            match grown(values, held, rows) {
                Ok(values) => self.v[layer] = values,
                Err(e) => {
                    // A layer's keys and values are as many. The keys keep the memory of the longer
                    // tensor until they grow again: to shrink a buffer may need another one, and
                    // the process ends where that is refused.
                    cut(&mut self.k[layer], had);
                    return Err(e.context(refused(self.cache_bytes(rows))));
                }
            }
        }
        Ok(())
    }

    /// Whether `layer` keeps K/V: one with a recurrent memory and no rows does not.
    fn has_cache(&self, layer: usize) -> bool {
        self.k[layer].shape.first() != Some(&0) || self.recurrent.get(layer).is_none_or(Option::is_none)
    }

    /// What the K/V of all layers takes with `rows` rows.
    fn cache_bytes(&self, rows: usize) -> u64 {
        let cached = |tensors: &[bfi_core::Tensor]| -> u64 {
            let layers = tensors.iter().enumerate().filter(|&(layer, _)| self.has_cache(layer));
            layers.map(|(_, t)| t.shape.get(1..3).map_or(0, |row| kv_cache::row_bytes(t.dtype, row[0], row[1]))).sum()
        };
        (cached(&self.k) + cached(&self.v)).saturating_mul(rows as u64)
    }
}

#[cfg(test)]
mod tests {
    use bfi_core::DType;

    use super::*;
    use crate::kv_plan::KvValues;
    use crate::state::StateLayout;

    #[test]
    fn a_state_has_a_step_of_rows_ahead_of_its_tokens_inside_the_context() {
        let rows = |tokens| kv_rows(tokens, 131_072);
        assert_eq!([0, 19, 2048, 4096, 80_000].map(rows), [256, 275, 2304, 4608, 90_000]);
        assert_eq!([120_000, 131_072].map(rows), [131_072; 2], "never past the context");
        assert_eq!((kv_rows(0, 8), kv_rows(5, 8)), (8, 8), "a short context at once");
        assert_eq!(kv_rows(usize::MAX, usize::MAX), usize::MAX);
    }

    #[test]
    fn a_growing_sequence_copies_each_row_few_times_and_has_few_too_many() {
        let (mut had, mut copied) = (kv_rows(0, usize::MAX), 0);
        for tokens in 1..=100_000 {
            if tokens > had {
                copied += had;
                had = kv_rows(tokens, usize::MAX);
            }
            assert!(had <= tokens + 256.max(tokens / 8), "{had} rows for {tokens} tokens");
        }
        assert!(copied <= 9 * 100_000, "{copied} rows copied");
    }

    fn layout(n_ctx: usize, kv_values: KvValues, kv_dtype: DType) -> StateLayout {
        StateLayout { n_layer: 2, n_ctx, n_head_kv: 1, head_dim: 32, kv_values, n_recurrent: 1, recurrent_shape: [1, 2, 2], kv_dtype }
    }

    fn rows(state: &SeqState) -> [Vec<usize>; 2] {
        let host = state.host().unwrap();
        [&host.k, &host.v].map(|tensors| tensors.iter().map(|t| t.shape[0]).collect())
    }

    #[test]
    fn only_the_layers_that_keep_rows_get_more_of_them() {
        for kv_dtype in [DType::F32, DType::F16, DType::Q8_0] {
            for (kv_values, values) in [(KvValues::Separate, vec![0, 300]), (KvValues::InKeyRow, vec![])] {
                let mut state = SeqState::allocate_by_kind(&layout(2, kv_values, kv_dtype), Some(&[true, false])).unwrap();
                state.make_room(2, 300).unwrap();
                assert_eq!(rows(&state)[0], [0, 2], "room enough");
                state.n = 2;
                state.make_room(200, 300).unwrap();
                assert_eq!(rows(&state), [vec![0, 300], values]);
                assert_eq!((state.n, state.host().unwrap().k[1].dtype), (2, kv_dtype));
            }
        }
    }

    #[test]
    fn a_state_without_a_row_yet_gets_its_first() {
        let mut state = SeqState::allocate_by_kind(&layout(0, KvValues::Separate, DType::Q8_0), Some(&[true, false])).unwrap();
        state.make_room(1, 8).unwrap();
        assert_eq!(rows(&state), [[0, 8], [0, 8]]);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn regression_room_that_cannot_be_had_is_an_error_with_its_size() {
        // regression: the memory for the whole context was asked for in advance, and a pass that
        // did not get its own ended the process.
        let mut state = SeqState::allocate(&layout(4, KvValues::Separate, DType::F32));
        state.n = 3;
        // Over 2^50 bytes a tensor, which no system maps.
        let more = 1usize << 48;
        let refused = state.make_room(more, usize::MAX).unwrap_err();
        let (tokens, bytes) = (more + 3, 2 * 2 * 128 * kv_rows(more + 3, usize::MAX) as u64);
        assert!(refused.to_string().starts_with(&format!("{tokens} tokens need {bytes} bytes of sequence state")), "{refused:#}");
        assert!(bfi_core::NoMemory::caused(&refused), "{refused:#}");
        assert_eq!((state.n, rows(&state)), (3, [vec![4, 4], vec![4, 4]]), "as it was");
    }
}
