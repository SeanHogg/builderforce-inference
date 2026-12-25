//! Whole-snapshot storage: each entry is a token sequence plus the model state after it,
//! found by a rolling prefix hash probed at every [`BLOCK`]-token boundary and at the
//! entry's end (then an exact token comparison, so a hash collision can never restore the
//! wrong state). Also owns [`Kept`], the K/V row container the paged store slices.

use std::collections::HashMap;

use bfi_core::{DType, Storage, Tensor};

use crate::lru::Lru;
use crate::{common_prefix, mix, Hit, BLOCK, HASH_SEED};

/// One K or V layer, kept as its used rows when the storage allows it.
pub(crate) enum Kept {
    Rows { shape: Vec<usize>, used: Vec<f32> },
    /// The used rows of a packed KV cache (f16, q8_0: `BFI_KV_TYPE`). Each (position,
    /// head) row is packed on its own, so the first `n` positions are a prefix of bytes.
    Packed { shape: [usize; 3], dtype: DType, used: Vec<u8> },
    Whole(Tensor),
}

impl Kept {
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Kept::Rows { used, .. } => used.len() * 4,
            Kept::Packed { used, .. } => used.len(),
            Kept::Whole(t) => tensor_bytes(t),
        }
    }

    /// Elements per token row (everything but the leading dimension).
    pub(crate) fn row_len(shape: &[usize]) -> usize {
        shape.iter().skip(1).product::<usize>().max(1)
    }

    pub(crate) fn from_owned(t: Tensor, n: usize) -> Self {
        let packed = Self::packed_shape(&t);
        match (t.storage, packed) {
            (Storage::F32(mut data), _) if !t.shape.is_empty() => {
                data.truncate(n * Self::row_len(&t.shape));
                data.shrink_to_fit();
                Kept::Rows { shape: t.shape, used: data }
            }
            (Storage::Quant { mut bytes, .. }, Some(shape)) => {
                bytes.truncate(n * (bytes.len() / shape[0]));
                bytes.shrink_to_fit();
                Kept::Packed { shape, dtype: t.dtype, used: bytes }
            }
            (storage, _) => Kept::Whole(Tensor { shape: t.shape, dtype: t.dtype, storage }),
        }
    }

    pub(crate) fn from_borrowed(t: &Tensor, n: usize) -> Self {
        match (&t.storage, Self::packed_shape(t), Self::kept_bytes(t, n)) {
            (Storage::F32(data), _, Some(b)) => Kept::Rows { shape: t.shape.clone(), used: data[..b / 4].to_vec() },
            (Storage::Quant { bytes, .. }, Some(shape), Some(b)) => {
                Kept::Packed { shape, dtype: t.dtype, used: bytes[..b].to_vec() }
            }
            _ => Kept::Whole(t.clone()),
        }
    }

    /// `[n_ctx, n_head_kv, head_dim]` of a packed KV cache whose rows can be sliced: a
    /// format `bfi_models::kv_cache::zeroed` allocates, a whole number of bytes per position.
    fn packed_shape(t: &Tensor) -> Option<[usize; 3]> {
        let Storage::Quant { bytes, .. } = &t.storage else { return None };
        let shape: [usize; 3] = t.shape.as_slice().try_into().ok()?;
        let packs = matches!(t.dtype, DType::F16 | DType::Q8_0) && shape[0] > 0 && bytes.len() % shape[0] == 0;
        packs.then_some(shape)
    }

    /// Bytes `from_borrowed(t, n)` keeps as rows, or `None` when it keeps `t` whole.
    fn kept_bytes(t: &Tensor, n: usize) -> Option<usize> {
        match &t.storage {
            Storage::F32(data) if !t.shape.is_empty() => Some((n * Self::row_len(&t.shape)).min(data.len()) * 4),
            Storage::Quant { bytes, .. } => Self::packed_shape(t).map(|s| (n * (bytes.len() / s[0])).min(bytes.len())),
            Storage::F32(_) => None,
        }
    }

    /// [`Self::bytes`] of `Self::from_borrowed(t, n)`, without the copy.
    pub(crate) fn borrowed_bytes(t: &Tensor, n: usize) -> usize {
        Self::kept_bytes(t, n).unwrap_or_else(|| tensor_bytes(t))
    }

    /// Whether `t` holds `n` plain f32 rows that [`Self::rows_of`] can slice.
    pub(crate) fn sliceable(t: &Tensor, n: usize) -> bool {
        matches!(&t.storage, Storage::F32(d) if !t.shape.is_empty() && d.len() >= n * Self::row_len(&t.shape))
    }

    /// Rows `from..to` of `t` (a page of a longer sequence), keeping `t`'s shape so the
    /// pages can be laid back end to end.
    pub(crate) fn rows_of(t: &Tensor, from: usize, to: usize) -> Option<Self> {
        match &t.storage {
            Storage::F32(d) if !t.shape.is_empty() => {
                let r = Self::row_len(&t.shape);
                (to * r <= d.len()).then(|| Kept::Rows { shape: t.shape.clone(), used: d[from * r..to * r].to_vec() })
            }
            _ => None,
        }
    }

    pub(crate) fn restore(&self) -> Tensor {
        match self {
            Kept::Rows { shape, used } => {
                let mut data = vec![0.0f32; shape.iter().product()];
                data[..used.len()].copy_from_slice(used);
                Tensor::f32(shape.clone(), data)
            }
            Kept::Packed { shape, dtype, used } => {
                // The same allocation a fresh sequence gets, with the kept rows laid back.
                let mut t = bfi_models::kv_cache::zeroed(*shape, *dtype);
                if let Storage::Quant { bytes, .. } = &mut t.storage {
                    bytes[..used.len()].copy_from_slice(used);
                }
                t
            }
            Kept::Whole(t) => t.clone(),
        }
    }
}
/// What [`Entry::new`] would count for an entry copied from `state`'s first `n` rows,
/// computed without copying (so an entry that cannot fit costs nothing).
pub(crate) fn borrowed_entry_bytes(tokens: usize, state: &bfi_models::SeqState, n: usize, logits: usize) -> usize {
    let kv = state.k.iter().chain(&state.v).map(|t| Kept::borrowed_bytes(t, n));
    entry_bytes(tokens, logits, kv, &state.recurrent)
}

/// The one byte count of an entry: its tokens, logits, kept K/V bytes and recurrent state.
fn entry_bytes(tokens: usize, logits: usize, kv: impl Iterator<Item = usize>, recurrent: &[Option<Tensor>]) -> usize {
    tokens * 4 + logits * 4 + kv.sum::<usize>() + recurrent.iter().flatten().map(tensor_bytes).sum::<usize>()
}

pub(crate) fn tensor_bytes(t: &Tensor) -> usize {
    match &t.storage {
        Storage::F32(v) => v.len() * 4,
        Storage::Quant { bytes, .. } => bytes.len(),
    }
}

pub(crate) struct Entry {
    pub(crate) tokens: Vec<u32>,
    k: Vec<Kept>,
    v: Vec<Kept>,
    recurrent: Vec<Option<Tensor>>,
    logits: Vec<f32>,
    pub(crate) rewindable: bool,
    pub(crate) bytes: usize,
    last_used: u64,
    /// Prefix hashes this entry is registered under in [`SnapshotStore::marks`].
    marks: Vec<u64>,
}

impl Entry {
    pub(crate) fn new(
        tokens: Vec<u32>,
        k: Vec<Kept>,
        v: Vec<Kept>,
        recurrent: Vec<Option<Tensor>>,
        logits: Vec<f32>,
    ) -> Self {
        let rewindable = recurrent.iter().all(Option::is_none);
        let bytes = entry_bytes(tokens.len(), logits.len(), k.iter().chain(&v).map(Kept::bytes), &recurrent);
        Self { tokens, k, v, recurrent, logits, rewindable, bytes, last_used: 0, marks: Vec::new() }
    }
}

#[derive(Default)]
pub(crate) struct SnapshotStore {
    entries: HashMap<u64, Entry>,
    /// Prefix hash → entries with that prefix at a block boundary or at their end.
    marks: HashMap<u64, Vec<u64>>,
    /// Every entry, in eviction order.
    lru: Lru,
    pub(crate) used_bytes: usize,
    next_id: u64,
}

impl SnapshotStore {
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.marks.clear();
        self.lru.clear();
        self.used_bytes = 0;
    }

    /// The best cached resume point for `ids`, or `None`.
    pub(crate) fn lookup(&self, ids: &[u32]) -> Option<Hit> {
        // Deepest probe first: walk once, remember every (len, entry) the hashes name.
        let mut probes: Vec<(usize, u64)> = Vec::new();
        let mut h = HASH_SEED;
        for (i, &t) in ids.iter().enumerate() {
            h = mix(h, t);
            if let Some(list) = self.marks.get(&h) {
                for &id in list {
                    probes.push((i + 1, id));
                }
            }
        }
        let mut best: Option<(usize, u64)> = None;
        for &(len, id) in probes.iter().rev() {
            if best.is_some_and(|(b, _)| b >= len + BLOCK) {
                break; // nothing shallower can extend past the best match
            }
            let Some(e) = self.entries.get(&id) else { continue };
            if e.tokens.len() < len || e.tokens[..len] != ids[..len] {
                continue; // hash collision
            }
            let matched = if e.rewindable {
                len + common_prefix(&e.tokens[len..], &ids[len..])
            } else if len == e.tokens.len() {
                len
            } else {
                continue; // a recurrent state cannot resume mid-entry
            };
            if best.is_none_or(|(b, _)| matched > b) {
                best = Some((matched, id));
            }
        }
        // A share shorter than one block reaches no boundary mark: compare the first
        // block of every rewindable entry directly (bounded by entries × BLOCK).
        if best.is_none_or(|(b, _)| b < BLOCK) {
            for (&id, e) in self.entries.iter().filter(|(_, e)| e.rewindable) {
                let matched = common_prefix(&e.tokens, ids);
                if matched > 0 && best.is_none_or(|(b, _)| matched > b) {
                    best = Some((matched, id));
                }
            }
        }
        let (matched, id) = best?;
        let e = &self.entries[&id];
        let restore = if matched == e.tokens.len() { matched } else { matched.min(ids.len().saturating_sub(1)) };
        (restore > 0).then_some(Hit { id, matched, restore, paged: false })
    }

    pub(crate) fn restore(
        &mut self,
        hit: Hit,
        tick: u64,
    ) -> Option<(bfi_models::SeqState, Option<bfi_models::Logits>)> {
        let e = self.entries.get_mut(&hit.id)?;
        self.lru.remove(e.last_used, hit.id);
        self.lru.insert(tick, hit.id);
        e.last_used = tick;
        let state = bfi_models::SeqState {
            n: hit.restore,
            k: e.k.iter().map(Kept::restore).collect(),
            v: e.v.iter().map(Kept::restore).collect(),
            recurrent: e.recurrent.clone(),
        };
        let logits = (hit.restore == e.tokens.len()).then(|| bfi_models::Logits { values: e.logits.clone() });
        Some((state, logits))
    }

    pub(crate) fn insert(&mut self, mut e: Entry, tick: u64) {
        // Marks: every BLOCK boundary (rewindable entries resume anywhere) and the end.
        let mut h = HASH_SEED;
        for (i, &t) in e.tokens.iter().enumerate() {
            h = mix(h, t);
            let len = i + 1;
            if len == e.tokens.len() || (e.rewindable && len % BLOCK == 0) {
                e.marks.push(h);
            }
        }
        e.last_used = tick;
        let id = self.next_id;
        self.next_id += 1;
        for &m in &e.marks {
            self.marks.entry(m).or_default().push(id);
        }
        self.used_bytes += e.bytes;
        self.lru.insert(tick, id);
        self.entries.insert(id, e);
    }

    /// An identical sequence, or (rewindable) any cached prefix of the new one, is
    /// redundant once the new entry exists.
    pub(crate) fn drop_superseded(&mut self, tokens: &[u32], rewindable: bool) {
        let mut doomed = Vec::new();
        for (&id, e) in &self.entries {
            let same = e.tokens.as_slice() == tokens;
            let covered = rewindable && e.rewindable && tokens.starts_with(&e.tokens);
            if same || covered {
                doomed.push(id);
            }
        }
        for id in doomed {
            self.remove(id);
        }
    }

    /// The least recently used entry: (last_used, id).
    pub(crate) fn oldest(&self) -> Option<(u64, u64)> {
        self.lru.oldest(None)
    }

    /// [`Self::oldest`] by the former scan of every entry.
    #[cfg(test)]
    pub(crate) fn scan_oldest(&self) -> Option<(u64, u64)> {
        self.entries.iter().map(|(&id, e)| (e.last_used, id)).min()
    }

    pub(crate) fn remove(&mut self, id: u64) {
        let Some(e) = self.entries.remove(&id) else { return };
        self.used_bytes -= e.bytes;
        self.lru.remove(e.last_used, id);
        for m in e.marks {
            if let Some(list) = self.marks.get_mut(&m) {
                list.retain(|&x| x != id);
                if list.is_empty() {
                    self.marks.remove(&m);
                }
            }
        }
    }
}

#[cfg(test)]
mod packed_tests;
