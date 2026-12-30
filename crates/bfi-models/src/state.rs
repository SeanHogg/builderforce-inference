//! Sequence state: a length and the memory behind it ([`SeqStore`]), which declares what it
//! can do ([`StateCaps`]). The CPU's memory is [`HostState`], allocated from [`StateLayout`].
//!
//! qwen3 uses a per-layer KV cache only (`n_recurrent = 0`). qwen35 fills
//! [`HostState::recurrent`] for gated-delta layers (`n_recurrent > 0`).

mod host;
mod kept;
mod room;
mod store;

use std::any::Any;
use std::ops::Range;

use anyhow::{ensure, Context};
use bfi_core::{DType, Tensor};

use crate::kv_plan::KvValues;

pub use host::HostState;
pub use room::kv_rows;
pub use store::{Checkpoint, Rewind, Saved, SeqStore, Snapshot, StateCaps, StateRows};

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
    /// The tokens there is room for: of a model's own layout, its context, which is the limit on a
    /// sequence. A host state has fewer until it needs them ([`SeqState::make_room`]).
    pub n_ctx: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Whether the K/V layers have value tensors.
    pub kv_values: KvValues,
    /// Gated-delta layers. Always 0 for qwen3.
    pub n_recurrent: usize,
    /// `[v_heads, d, d]` per recurrent layer. Unused for qwen3.
    pub recurrent_shape: [usize; 3],
    /// The KV cache's storage type (`crate::kv_cache`): F32, F16 or `Q8_0`.
    pub kv_dtype: DType,
}

impl StateLayout {
    /// What a host state of this layout can do, known before one is allocated.
    pub fn caps(&self) -> StateCaps {
        let rewind = if self.n_recurrent == 0 { Rewind::InPlace } else { Rewind::No };
        StateCaps { rewind, snapshot: Snapshot::Host }
    }

    /// Bytes of `caches` layers' K/V and `memories` layers' recurrent memory; `None` past
    /// 64 bits.
    fn bytes(&self, caches: usize, memories: usize) -> Option<u64> {
        let row = crate::kv_cache::row_bytes(self.kv_dtype, self.n_head_kv, self.head_dim);
        let product = |factors: &[u64]| factors.iter().try_fold(1u64, |n, &f| n.checked_mul(f));
        let kv = product(&[self.kv_values.tensors(), caches as u64, self.n_ctx as u64, row])?;
        let [heads, a, b] = self.recurrent_shape.map(|d| d as u64);
        kv.checked_add(product(&[4, memories as u64, heads, a, b])?)
    }
}

/// One sequence: its length and its memory. Who needs the CPU's tensors asks for
/// [`Self::host`]; everyone else asks for a capability.
pub struct SeqState {
    /// Tokens already committed to the cache.
    pub n: usize,
    store: Box<dyn SeqStore>,
}

impl SeqState {
    /// `store` already holding `n` tokens.
    pub fn new(n: usize, store: Box<dyn SeqStore>) -> Self {
        Self { n, store }
    }

    /// Host tensors already holding `n` tokens (the fields of [`HostState`]).
    pub fn from_host(n: usize, k: Vec<Tensor>, v: Vec<Tensor>, recurrent: Vec<Option<Tensor>>) -> Self {
        Self::new(n, Box::new(HostState { k, v, recurrent }))
    }

    /// An empty host state where every layer has all that `layout` names, for a layout known
    /// to be small: it panics when the memory cannot be had. A model's own states
    /// ([`crate::Model::new_state`]) are an error then, and hold only what each layer uses.
    pub fn allocate(layout: &StateLayout) -> Self {
        Self::allocate_by_kind(layout, None).unwrap_or_else(|e| panic!("{e:#}"))
    }

    /// An empty host state with K/V for the full-attention layers and a memory for the
    /// recurrent ones ([`crate::Model::recurrent_layers`]).
    pub fn allocate_by_kind(layout: &StateLayout, recurrent: Option<&[bool]>) -> anyhow::Result<Self> {
        Ok(Self::new(0, Box::new(HostState::allocate(layout, recurrent)?)))
    }

    /// The CPU's tensors; an error for a state that lives elsewhere (another model's).
    pub fn host(&self) -> anyhow::Result<&HostState> {
        self.store_as().context(NOT_HOST)
    }

    /// The memory, where it is an `S`.
    pub(crate) fn store_as<S: SeqStore>(&self) -> Option<&S> {
        (&*self.store as &dyn Any).downcast_ref()
    }

    pub fn host_mut(&mut self) -> anyhow::Result<&mut HostState> {
        (&mut *self.store as &mut dyn Any).downcast_mut().context(NOT_HOST)
    }

    pub fn caps(&self) -> StateCaps {
        self.store.caps()
    }

    /// Whether [`Self::rewind`] can drop tokens: true for KV-only state. A recurrent
    /// state folds every token in and cannot be un-folded.
    pub fn is_rewindable(&self) -> bool {
        self.caps().rewind == Rewind::InPlace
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
        self.store.clear();
    }

    /// Where the sequence is now, to [`Self::roll_back`] to after forwarding tokens that
    /// may be rejected. Copies only what a rewind cannot bring back; an error without the
    /// memory for that.
    pub fn checkpoint(&self) -> anyhow::Result<Checkpoint> {
        Ok(Checkpoint { n: self.n, saved: self.store.checkpoint()? })
    }

    /// Drop the tokens past `keep` of those forwarded since `from`. Returns how many
    /// tokens the state now holds: `keep`, or fewer when it could only go back to `from`,
    /// and the caller then forwards the ones up to `keep` again.
    pub fn roll_back(&mut self, from: Checkpoint, keep: usize) -> anyhow::Result<usize> {
        ensure!(from.n <= keep && keep <= self.n, "roll back to {keep} tokens: not in {}..={}", from.n, self.n);
        if keep == self.n {
            return Ok(keep);
        }
        let Some(saved) = from.saved else {
            ensure!(self.rewind(keep), "roll back to {keep} tokens: the state cannot rewind");
            return Ok(keep);
        };
        ensure!(self.store.roll_back(saved), "roll back to {keep} tokens: a checkpoint of another kind of state");
        self.n = from.n;
        Ok(self.n)
    }

    /// The sequence so far, copied; `None` where the store cannot be copied out
    /// ([`Snapshot::No`]) or the memory for the copy cannot be had.
    pub fn snapshot(&self) -> Option<Box<dyn StateRows>> {
        self.store.snapshot(self.n)
    }

    /// [`Self::snapshot`] of a finished sequence, without a copy where the store can.
    pub fn into_snapshot(self) -> Option<Box<dyn StateRows>> {
        self.store.into_snapshot(self.n)
    }

    /// Bytes a snapshot of the first `n` tokens would hold.
    pub fn snapshot_bytes(&self, n: usize) -> usize {
        self.store.snapshot_bytes(n)
    }

    /// Whether [`Self::page`] can cut rows out of this sequence.
    pub fn can_page(&self) -> bool {
        self.store.can_page(self.n)
    }

    /// Rows `rows` of this sequence on their own, copied; `None` as for [`Self::snapshot`].
    pub fn page(&self, rows: Range<usize>) -> Option<Box<dyn StateRows>> {
        self.store.page(self.n, rows)
    }
}

const NOT_HOST: &str = "this sequence state is not in host memory";

#[cfg(test)]
#[path = "state/seq_tests.rs"]
mod seq_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tutil;

    fn layout(n_recurrent: usize) -> StateLayout {
        StateLayout {
            n_layer: 2,
            n_ctx: 8,
            n_head_kv: 1,
            head_dim: 2,
            kv_values: KvValues::Separate,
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
        r.host_mut().unwrap().recurrent[0] = Some(tutil::ones_f32(vec![1, 2, 2]));
        *r.host_mut().unwrap().conv_history(1) = Some(tutil::ones_f32(vec![1, 4]));
        r.rewind_or_clear(3);
        assert_eq!((r.n, r.host().unwrap().recurrent.len()), (3, 4), "nothing to drop");
        r.rewind_or_clear(2);
        assert_eq!((r.n, r.host().unwrap().recurrent.len()), (0, 2));
        let zeros = |m: &Option<Tensor>| tutil::as_f32(m.as_ref().unwrap()).unwrap() == [0.0; 4];
        assert!(r.host().unwrap().recurrent.iter().all(zeros));
    }
}
