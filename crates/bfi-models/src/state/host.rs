//! The CPU's sequence memory: one K and one V tensor a layer (K alone where it holds the
//! values too), plus the recurrent tensors of a hybrid model. [`HostRows`] is its snapshot.

use std::any::Any;
use std::ops::Range;

use anyhow::Context;
use bfi_core::{Backend, CpuBackend, DType, Storage, Tensor};

use super::kept::{copied_memories, tensor_bytes, Kept};
use super::room::kv_rows;
use super::store::{Rewind, Saved, SeqStore, Snapshot, StateCaps, StateRows};
use super::{SeqState, StateLayout};
use crate::kv_plan::KvValues;

pub struct HostState {
    /// One per layer: `[rows, n_head_kv, head_dim]`, with no rows for a recurrent layer. The rows
    /// are those there is room for now ([`SeqState::make_room`]), not the model's context.
    pub k: Vec<Tensor>,
    /// As [`Self::k`]; empty for a model whose values are in its key rows
    /// ([`KvValues::InKeyRow`]).
    pub v: Vec<Tensor>,
    /// Per-layer recurrent state; `None` for full-attention layers. A gated-delta layer
    /// with a causal conv adds a second entry, `n_layer` further on: the conv's last input
    /// rows ([`Self::conv_history`]). Whoever snapshots or restores this list whole keeps both.
    pub recurrent: Vec<Option<Tensor>>,
}

/// What a host state with these recurrent tensors can do.
fn host_caps(recurrent: &[Option<Tensor>]) -> StateCaps {
    let rewind = if recurrent.iter().all(Option::is_none) { Rewind::InPlace } else { Rewind::No };
    StateCaps { rewind, snapshot: Snapshot::Host }
}

fn recurrent_bytes(recurrent: &[Option<Tensor>]) -> usize {
    recurrent.iter().flatten().map(tensor_bytes).sum()
}

impl HostState {
    /// `recurrent` as in [`SeqState::allocate_by_kind`].
    pub(super) fn allocate(layout: &StateLayout, recurrent: Option<&[bool]>) -> anyhow::Result<Self> {
        let is = |layer: usize, kind: bool| recurrent.is_none_or(|kinds| kinds[layer] == kind);
        let cache = |layer: usize| {
            let rows = if is(layer, false) { layout.n_ctx } else { 0 };
            crate::kv_cache::try_zeroed([rows, layout.n_head_kv, layout.head_dim], layout.kv_dtype)
        };
        let shape = layout.recurrent_shape;
        let has_memory = layout.n_recurrent > 0 && shape.iter().all(|&d| d > 0);
        let memory = |layer: usize| (has_memory && is(layer, true)).then(|| CpuBackend.alloc(&shape, DType::F32)).transpose();
        let layers = || 0..layout.n_layer;
        let allocate = || -> anyhow::Result<Self> {
            Ok(Self {
                k: layers().map(cache).collect::<anyhow::Result<_>>()?,
                v: match layout.kv_values {
                    KvValues::Separate => layers().map(cache).collect::<anyhow::Result<_>>()?,
                    KvValues::InKeyRow => Vec::new(),
                },
                recurrent: layers().map(memory).collect::<anyhow::Result<_>>()?,
            })
        };
        allocate().with_context(|| {
            let caches = layers().filter(|&l| is(l, false)).count();
            let memories = if has_memory { layers().filter(|&l| is(l, true)).count() } else { 0 };
            let bytes = layout.bytes(caches, memories).map_or("over 2^64".into(), |b| b.to_string());
            format!(
                "a context of {} tokens needs {bytes} bytes of sequence state, which cannot be allocated: use a smaller context",
                layout.n_ctx
            )
        })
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

    /// Whether the K/V tensors are exactly `n` rows long (the GPU export), with no room for more.
    fn is_exact(&self, n: usize) -> bool {
        self.k.first().is_some_and(|t| t.shape.first() == Some(&n))
    }
}

impl SeqStore for HostState {
    fn caps(&self) -> StateCaps {
        host_caps(&self.recurrent)
    }

    fn snapshot(&self, n: usize) -> Option<Box<dyn StateRows>> {
        let kept = |ts: &[Tensor]| ts.iter().map(|t| Kept::from_borrowed(t, n)).collect::<anyhow::Result<Vec<_>>>().ok();
        let (k, v, recurrent) = (kept(&self.k)?, kept(&self.v)?, copied_memories(&self.recurrent).ok()?);
        Some(Box::new(HostRows { k, v, recurrent, exact: self.is_exact(n) }))
    }

    fn into_snapshot(self: Box<Self>, n: usize) -> Option<Box<dyn StateRows>> {
        let exact = self.is_exact(n);
        let kept = |ts: Vec<Tensor>| ts.into_iter().map(|t| Kept::from_owned(t, n)).collect();
        Some(Box::new(HostRows { k: kept(self.k), v: kept(self.v), recurrent: self.recurrent, exact }))
    }

    fn snapshot_bytes(&self, n: usize) -> usize {
        let kv = self.k.iter().chain(&self.v).map(|t| Kept::borrowed_bytes(t, n));
        kv.sum::<usize>() + recurrent_bytes(&self.recurrent)
    }

    fn can_page(&self, n: usize) -> bool {
        self.caps().rewind == Rewind::InPlace && self.k.iter().chain(&self.v).all(|t| Kept::sliceable(t, n))
    }

    fn page(&self, n: usize, rows: Range<usize>) -> Option<Box<dyn StateRows>> {
        let cut = |ts: &[Tensor]| ts.iter().map(|t| Kept::rows_of(t, rows.start, rows.end)).collect::<Option<Vec<_>>>();
        Some(Box::new(HostRows { k: cut(&self.k)?, v: cut(&self.v)?, recurrent: Vec::new(), exact: self.is_exact(n) }))
    }

    fn checkpoint(&self) -> anyhow::Result<Option<Saved>> {
        if self.caps().rewind == Rewind::InPlace {
            return Ok(None);
        }
        let recurrent = copied_memories(&self.recurrent).context("no memory for a checkpoint of the sequence")?;
        Ok(Some(Box::new(recurrent)))
    }

    fn roll_back(&mut self, saved: Saved) -> bool {
        let Ok(recurrent) = saved.downcast::<Vec<Option<Tensor>>>() else { return false };
        self.recurrent = *recurrent;
        true
    }

    fn clear(&mut self) {
        // The conv histories follow the layers' own entries.
        self.recurrent.truncate(self.k.len());
        for memory in self.recurrent.iter_mut().flatten() {
            match &mut memory.storage {
                Storage::F32(values) => values.fill(0.0),
                Storage::Quant { bytes, .. } => bytes.fill(0),
                Storage::Interleaved(_) => panic!("a memory is never interleaved"),
            }
        }
    }
}

/// Rows of a [`HostState`]: all it used, or one page.
struct HostRows {
    k: Vec<Kept>,
    v: Vec<Kept>,
    recurrent: Vec<Option<Tensor>>,
    /// [`HostState::is_exact`] of the source: decides the leading dimension of a join.
    exact: bool,
}

impl StateRows for HostRows {
    fn caps(&self) -> StateCaps {
        host_caps(&self.recurrent)
    }

    fn bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(Kept::bytes).sum::<usize>() + recurrent_bytes(&self.recurrent)
    }

    fn restore(&self, n: usize) -> anyhow::Result<SeqState> {
        let back = |kept: &[Kept]| kept.iter().map(|kept| kept.restore(n)).collect::<anyhow::Result<Vec<_>>>();
        Ok(SeqState::from_host(n, back(&self.k)?, back(&self.v)?, copied_memories(&self.recurrent)?))
    }

    fn join(&self, pages: &[&dyn StateRows], n: usize) -> anyhow::Result<SeqState> {
        const FOREIGN: &str = "pages of different kinds of state";
        let pages = pages.iter().map(|&p| (p as &dyn Any).downcast_ref::<Self>()).collect::<Option<Vec<_>>>().context(FOREIGN)?;
        let lay = |pick: fn(&Self) -> &Vec<Kept>, l: usize| {
            let layer = pages.iter().map(|page| pick(page).get(l)).collect::<Option<Vec<_>>>().context(FOREIGN)?;
            let lead = if self.exact { n } else { layer.last().map_or(n, |tip| kv_rows(n, tip.capacity())) };
            Kept::join(&layer, lead)
        };
        let layers = self.k.len();
        let k = (0..layers).map(|l| lay(|page| &page.k, l)).collect::<anyhow::Result<Vec<_>>>()?;
        let v = (0..self.v.len()).map(|l| lay(|page| &page.v, l)).collect::<anyhow::Result<Vec<_>>>()?;
        Ok(SeqState::from_host(n, k, v, vec![None; layers]))
    }
}
