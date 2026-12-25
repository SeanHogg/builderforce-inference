//! Sequence state the runtime allocates from [`StateLayout`].
//!
//! qwen3 uses a per-layer KV cache only (`n_recurrent = 0`). qwen35 fills
//! [`SeqState::recurrent`] for gated-delta layers (`n_recurrent > 0`).

use bfi_core::{DType, Tensor};

use crate::tutil;

/// Last-token logits, length `n_vocab`.
#[derive(Clone, Debug)]
pub struct Logits {
    pub values: Vec<f32>,
}

impl Logits {
    pub fn n_vocab(&self) -> usize {
        self.values.len()
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }
}

/// What [`crate::Model::state_layout`] tells the runtime to allocate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateLayout {
    pub n_layer: usize,
    /// KV capacity (context length).
    pub n_ctx: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Gated-delta layers. Always 0 for qwen3.
    pub n_recurrent: usize,
    /// `[v_heads, d, d]` per recurrent layer. Unused for qwen3.
    pub recurrent_shape: [usize; 3],
    /// The KV cache's storage type (`crate::kv_cache`): F32, F16 or `Q8_0`.
    pub kv_dtype: DType,
}

/// Per-sequence KV (and later recurrent) state.
pub struct SeqState {
    /// Tokens already committed to the cache.
    pub n: usize,
    /// Per full-attention layer: `[n_ctx, n_head_kv, head_dim]`.
    pub k: Vec<Tensor>,
    pub v: Vec<Tensor>,
    /// Per-layer recurrent state; `None` for full-attention layers. A gated-delta layer
    /// with a causal conv adds a second entry, `n_layer` further on: the conv's last input
    /// rows ([`Self::conv_history`]). Whoever snapshots or restores this list whole keeps both.
    pub recurrent: Vec<Option<Tensor>>,
}

impl SeqState {
    pub fn allocate(layout: &StateLayout) -> Self {
        let kv_shape = [layout.n_ctx, layout.n_head_kv, layout.head_dim];
        let kv = layout.kv_dtype;
        let k = (0..layout.n_layer).map(|_| crate::kv_cache::zeroed(kv_shape, kv)).collect();
        let v = (0..layout.n_layer).map(|_| crate::kv_cache::zeroed(kv_shape, kv)).collect();
        let rec_shape = layout.recurrent_shape;
        let recurrent = (0..layout.n_layer)
            .map(|_| {
                if layout.n_recurrent > 0 && rec_shape.iter().all(|&d| d > 0) {
                    Some(tutil::zeros_f32(rec_shape.to_vec()))
                } else {
                    None
                }
            })
            .collect();
        Self {
            n: 0,
            k,
            v,
            recurrent,
        }
    }

    /// `layer`'s causal-conv history: its last `min(n, kernel - 1)` input rows, `None`
    /// before the first token. Kept in [`Self::recurrent`], after the layers' own entries.
    pub(crate) fn conv_history(&mut self, layer: usize) -> &mut Option<Tensor> {
        let at = self.k.len() + layer;
        if self.recurrent.len() <= at {
            self.recurrent.resize_with(at + 1, || None);
        }
        &mut self.recurrent[at]
    }

    /// Whether [`Self::rewind`] can drop tokens: true for KV-only state. A recurrent
    /// state folds every token in and cannot be un-folded.
    pub fn is_rewindable(&self) -> bool {
        self.recurrent.iter().all(Option::is_none)
    }

    /// Roll the sequence back to its first `n` tokens (a rejected speculative draft, a
    /// prompt that diverges from what is held). K/V rows past `n` stay in memory and are
    /// overwritten by the next forward, which only ever reads rows `..n + t`. Returns
    /// false, changing nothing, when `n` is past the end or the state cannot rewind.
    pub fn rewind(&mut self, n: usize) -> bool {
        if n > self.n || !self.is_rewindable() {
            return false;
        }
        self.n = n;
        true
    }

    /// Keep the first `n` tokens where the state can rewind, else none: a recurrent state
    /// starts over as [`Self::allocate`] made it. `n` at or past the end changes nothing.
    pub(crate) fn rewind_or_clear(&mut self, n: usize) {
        if n >= self.n || self.rewind(n) {
            return;
        }
        self.n = 0;
        // The conv histories follow the layers' own entries.
        self.recurrent.truncate(self.k.len());
        for memory in self.recurrent.iter_mut().flatten() {
            *memory = tutil::zeros_f32(memory.shape.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(n_recurrent: usize) -> StateLayout {
        StateLayout {
            n_layer: 2,
            n_ctx: 8,
            n_head_kv: 1,
            head_dim: 2,
            n_recurrent,
            recurrent_shape: if n_recurrent > 0 { [1, 2, 2] } else { [0, 0, 0] },
            kv_dtype: DType::F32,
        }
    }

    #[test]
    fn rewind_drops_tokens_of_a_kv_state() {
        let mut s = SeqState::allocate(&layout(0));
        s.n = 6;
        assert!(s.is_rewindable());
        assert!(s.rewind(4));
        assert_eq!(s.n, 4);
        assert!(s.rewind(4), "rewinding to the current length is a no-op");
        assert!(s.rewind(0));
        assert_eq!(s.n, 0);
    }

    #[test]
    fn rewind_refuses_past_the_end_and_recurrent_state() {
        let mut s = SeqState::allocate(&layout(0));
        s.n = 3;
        assert!(!s.rewind(5));
        assert_eq!(s.n, 3, "unchanged");

        let mut r = SeqState::allocate(&layout(1));
        r.n = 3;
        assert!(!r.is_rewindable());
        assert!(!r.rewind(1));
        assert_eq!(r.n, 3, "a recurrent state is never rewound");
    }
    #[test]
    fn rewind_or_clear_starts_a_recurrent_state_over() {
        let mut kv = SeqState::allocate(&layout(0));
        kv.n = 3;
        kv.rewind_or_clear(5);
        assert_eq!(kv.n, 3, "past the end");
        kv.rewind_or_clear(1);
        assert_eq!(kv.n, 1, "a KV state keeps the prefix");

        let mut r = SeqState::allocate(&layout(1));
        r.n = 3;
        r.recurrent[0] = Some(tutil::ones_f32(vec![1, 2, 2]));
        *r.conv_history(1) = Some(tutil::ones_f32(vec![1, 4]));
        r.rewind_or_clear(3);
        assert_eq!((r.n, r.recurrent.len()), (3, 4), "nothing to drop");
        r.rewind_or_clear(2);
        assert_eq!((r.n, r.recurrent.len()), (0, 2));
        let zeros = |m: &Option<Tensor>| tutil::as_f32(m.as_ref().unwrap()).unwrap() == [0.0; 4];
        assert!(r.recurrent.iter().all(zeros));
    }
}
