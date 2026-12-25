//! The `(sin, cos)` pairs one forward step rotates by.
//!
//! An angle depends only on the rope params, the pair index and the token's position, so
//! every layer's Q and K of a step rotate by the SAME table. [`angles`] keeps the last
//! [`KEPT`] tables of the calling thread and builds one only when the params or the
//! positions change: a step computes `tokens × pairs` angles, not `2 × layers` times that.

use std::cell::Cell;
use std::rc::Rc;

use crate::backend::RopeParams;
use crate::{par, scratch};

/// Tables a thread keeps: a gemma3 step alternates between two (its windowed and its
/// global layers have their own frequency base).
const KEPT: usize = 2;
/// Fewest angles one build task computes: a decode step's token is one inline task.
const MIN_TASK_ANGLES: usize = 1 << 10;

thread_local! {
    /// This thread's last tables, most recent first.
    static RECENT: Cell<Vec<Rc<Angles>>> = const { Cell::new(Vec::new()) };
}

#[cfg(test)]
thread_local! {
    /// Angles computed by the tables this thread built.
    pub(super) static COMPUTED: Cell<usize> = const { Cell::new(0) };
}

/// Bytes of the tables this thread keeps.
#[cfg(test)]
pub(super) fn kept_bytes() -> usize {
    let recent = RECENT.with(Cell::take);
    let bytes = recent.iter().map(|a| a.bytes()).sum();
    RECENT.with(|c| c.set(recent));
    bytes
}

/// How a mode pairs the dims of a head and indexes the frequency of each pair.
#[derive(Clone, Copy)]
pub(super) enum Pairing {
    /// GPT-J / llama: dims `(2i, 2i + 1)`, exponent `2i / n_rot`.
    Adjacent,
    /// llama.cpp NEOX (qwen2 / qwen3): dims `(i, i + n_rot/2)`, exponent `2i / n_rot`.
    Neox,
}

/// One rotated stretch of every head: dims `offset..` paired by `pairing`, `half` pairs,
/// pair `i`'s angle `pos · freq_scale / denom[i]`.
pub(super) struct Span {
    pub offset: usize,
    pub half: usize,
    pub pairing: Pairing,
    /// `freq_base^(2i / n_rot)` per pair.
    denom: Vec<f32>,
}

/// Everything besides the positions that a table depends on (floats by bit pattern).
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    head_dim: usize,
    n_rot: usize,
    freq_base: u32,
    freq_scale: u32,
    attn: u32,
    neox: bool,
    /// `rope_multi`'s sections.
    sections: Option<[usize; 4]>,
}

/// The table of one (params, positions).
pub(super) struct Angles {
    key: Key,
    pos: Vec<i32>,
    pub spans: Vec<Span>,
    /// Pairs per token, all spans.
    pairs: usize,
    /// Per token, each span's `(sin, cos)` (times `attn_factor`), span after span.
    table: Vec<(f32, f32)>,
}

impl Angles {
    /// Token `t`'s pairs, in span order.
    pub fn token(&self, t: usize) -> &[(f32, f32)] {
        &self.table[t * self.pairs..(t + 1) * self.pairs]
    }

    fn bytes(&self) -> usize {
        std::mem::size_of_val(self.table.as_slice())
    }

    fn new(key: Key, pos: &[i32]) -> Self {
        let spans = spans(&key);
        let pairs: usize = spans.iter().map(|s| s.half).sum();
        let mut table = vec![(0.0, 0.0); pos.len() * pairs];
        let (fs, attn) = (f32::from_bits(key.freq_scale), f32::from_bits(key.attn));
        if pairs > 0 {
            // One position per token of the step (`rope_impl` checks it).
            let n_tokens = pos.len();
            let per_task = MIN_TASK_ANGLES.div_ceil(pairs);
            par::for_each_chunk_indexed(par::Pool::for_tokens(n_tokens), &mut table, per_task * pairs, |c, part| {
                for (j, row) in part.chunks_exact_mut(pairs).enumerate() {
                    let p = pos[c * per_task + j] as f32;
                    for (sc, &den) in row.iter_mut().zip(spans.iter().flat_map(|s| &s.denom)) {
                        let theta = (p * fs) / den;
                        let (sin, cos) = theta.sin_cos();
                        *sc = (sin * attn, cos * attn);
                    }
                }
            });
        }
        #[cfg(test)]
        COMPUTED.with(|c| c.set(c.get() + table.len()));
        Angles { key, pos: pos.to_vec(), spans, pairs, table }
    }
}

/// The table for heads of `head_dim` at `pos`: this thread's kept one, or a new one. A
/// table over [`scratch::RETAIN_BYTES`] is kept for its own step only: the first call at
/// other positions (the next step's) drops it. As in [`scratch::with`], the kept
/// tables are taken out of their cell and put back, so no borrow is held.
pub(super) fn angles(head_dim: usize, params: &RopeParams, multi: bool, pos: &[i32]) -> Rc<Angles> {
    let n_rot = if params.n_rot > 0 { params.n_rot } else { params.n_dims };
    let attn = if params.attn_factor == 0.0 { 1.0 } else { params.attn_factor };
    let key = Key {
        head_dim,
        n_rot: n_rot.min(head_dim),
        freq_base: params.freq_base.to_bits(),
        freq_scale: params.freq_scale.to_bits(),
        attn: attn.to_bits(),
        neox: !multi && params.neox,
        sections: params.sections.filter(|_| multi),
    };
    let mut recent = RECENT.with(Cell::take);
    recent.retain(|a| a.bytes() <= scratch::RETAIN_BYTES || a.pos == pos);
    let found = match recent.iter().position(|a| a.key == key && a.pos == pos) {
        Some(i) => recent.remove(i),
        None => Rc::new(Angles::new(key, pos)),
    };
    recent.truncate(KEPT - 1);
    recent.insert(0, Rc::clone(&found));
    RECENT.with(|c| c.set(recent));
    found
}

/// The span over dims `offset..offset + n_rot` (cut to the head and, adjacent, to whole
/// pairs), or `None` when it holds no pair.
fn span(head_dim: usize, offset: usize, n_rot: usize, freq_base: f32, pairing: Pairing) -> Option<Span> {
    let n_rot = n_rot.min(head_dim.saturating_sub(offset));
    let n_rot = match pairing {
        Pairing::Adjacent => n_rot - (n_rot % 2),
        Pairing::Neox => n_rot,
    };
    let half = n_rot / 2;
    let denom = (0..half).map(|i| freq_base.powf((2 * i) as f32 / n_rot as f32)).collect();
    (half > 0).then_some(Span { offset, half, pairing, denom })
}

/// Every span a call rotates: one per section of a sectioned `rope_multi`, else one
/// (NEOX or adjacent).
fn spans(key: &Key) -> Vec<Span> {
    let fb = f32::from_bits(key.freq_base);
    let pairing = if key.neox { Pairing::Neox } else { Pairing::Adjacent };
    match key.sections {
        Some(sections) => section_spans(key.head_dim, key.n_rot, sections, fb),
        None => span(key.head_dim, 0, key.n_rot, fb, pairing).into_iter().collect(),
    }
}

/// `rope_multi` sections: each section's pairs, angles counted from the section start.
fn section_spans(head_dim: usize, n_rot: usize, sections: [usize; 4], freq_base: f32) -> Vec<Span> {
    let sum: usize = sections.iter().sum();
    let pair_counts = if n_rot >= 2 && sum == n_rot / 2 {
        sections
    } else if sum == n_rot {
        [sections[0] / 2, sections[1] / 2, sections[2] / 2, sections[3] / 2]
    } else {
        sections
    };
    let mut out = Vec::new();
    let mut offset = 0usize;
    for &npairs in &pair_counts {
        let ne = npairs.saturating_mul(2);
        if ne == 0 {
            continue;
        }
        if offset + ne > head_dim {
            break;
        }
        out.extend(span(head_dim, offset, ne, freq_base, Pairing::Adjacent));
        offset += ne;
    }
    out
}
