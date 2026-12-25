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

/// The rotated dims of every head, paired by `pairing`: `half` pairs, pair `i`'s angle
/// `pos · freq_scale / denom[i]`.
pub(super) struct Span {
    pub half: usize,
    pub pairing: Pairing,
    /// `freq_base^(2i / n_rot)` per pair.
    denom: Vec<f32>,
}

/// Everything besides the positions that a table depends on (floats by bit pattern).
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    /// Cut to the head.
    n_rot: usize,
    freq_base: u32,
    freq_scale: u32,
    attn: u32,
    neox: bool,
}

/// The table of one (params, positions).
pub(super) struct Angles {
    key: Key,
    pos: Vec<i32>,
    pub span: Span,
    /// Per token, each pair's `(sin, cos)` (times `attn_factor`).
    table: Vec<(f32, f32)>,
}

impl Angles {
    /// Token `t`'s pairs.
    pub fn token(&self, t: usize) -> &[(f32, f32)] {
        &self.table[t * self.span.half..(t + 1) * self.span.half]
    }

    fn bytes(&self) -> usize {
        std::mem::size_of_val(self.table.as_slice())
    }

    fn new(key: Key, pos: &[i32]) -> Self {
        let span = Span::new(&key);
        let pairs = span.half;
        let mut table = vec![(0.0, 0.0); pos.len() * pairs];
        let (fs, attn) = (f32::from_bits(key.freq_scale), f32::from_bits(key.attn));
        if pairs > 0 {
            // One position per token of the step (`rope_impl` checks it).
            let n_tokens = pos.len();
            let per_task = MIN_TASK_ANGLES.div_ceil(pairs);
            par::for_each_chunk_indexed(par::Pool::for_tokens(n_tokens), &mut table, per_task * pairs, |c, part| {
                for (j, row) in part.chunks_exact_mut(pairs).enumerate() {
                    let p = pos[c * per_task + j] as f32;
                    for (sc, &den) in row.iter_mut().zip(&span.denom) {
                        let theta = (p * fs) / den;
                        let (sin, cos) = theta.sin_cos();
                        *sc = (sin * attn, cos * attn);
                    }
                }
            });
        }
        #[cfg(test)]
        COMPUTED.with(|c| c.set(c.get() + table.len()));
        Angles { key, pos: pos.to_vec(), span, table }
    }
}

/// The table for heads of `head_dim` at `pos`: this thread's kept one, or a new one. A
/// table over [`scratch::RETAIN_BYTES`] is kept for its own step only: the first call at
/// other positions (the next step's) drops it. As in [`scratch::with`], the kept
/// tables are taken out of their cell and put back, so no borrow is held.
pub(super) fn angles(head_dim: usize, params: &RopeParams, pos: &[i32]) -> Rc<Angles> {
    let n_rot = if params.n_rot > 0 { params.n_rot } else { params.n_dims };
    let attn = if params.attn_factor == 0.0 { 1.0 } else { params.attn_factor };
    let key = Key {
        n_rot: n_rot.min(head_dim),
        freq_base: params.freq_base.to_bits(),
        freq_scale: params.freq_scale.to_bits(),
        attn: attn.to_bits(),
        neox: params.neox,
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

impl Span {
    /// The span of `key`'s first `n_rot` dims (adjacent: cut to whole pairs).
    fn new(key: &Key) -> Self {
        let (pairing, n_rot) = match key.neox {
            true => (Pairing::Neox, key.n_rot),
            false => (Pairing::Adjacent, key.n_rot - key.n_rot % 2),
        };
        let (half, base) = (n_rot / 2, f32::from_bits(key.freq_base));
        let denom = (0..half).map(|i| base.powf((2 * i) as f32 / n_rot as f32)).collect();
        Self { half, pairing, denom }
    }
}
