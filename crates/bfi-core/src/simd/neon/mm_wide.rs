//! `smmla` 16-row group kernels (`crate::simd::wide`, `FEAT_I8MM`): 16 repacked weight
//! rows × a token panel, two rows and two tokens per instruction.
//!
//! A group is two 8-row halves, one after the other, each in the mm layout
//! (`simd::repack::put_mm`, after ik_llama.cpp's interleaved `_r8` rows, see
//! `THIRD_PARTY_NOTICES`: per 8-byte chunk, four row pairs of 16 bytes). A half meets
//! [`Q8_TOKENS`] or [`K_TOKENS`] tokens at a time, so its sums (one register per row pair and token pair)
//! stay in registers. Lanes are `[r·t, r·t', r'·t, r'·t']` from the first multiply to the
//! last fold; only the final store regroups them by token. An odd last token is
//! multiplied against itself and the duplicate column dropped ([`pair`]).
//!
//! Every lane is the 1-row tile's exact integer, and the folds are its float operations
//! in its order, so the outputs are the tile's bit for bit:
//! - **q8** ([`q8_tile`], shared with the 8-row groups): `acc = fma(d_w · d_y, Σ w·y, acc)` per 32 weights.
//! - **k** ([`k_tile`]), layout [`KBytes`]: `S = Σ_j a_j · Σ u·y` with ONE i32 multiply per
//!   sub-block that shares a scale (32 weights for `Q4_K` / `Q5_K`, 16 for `Q6_K`), then
//!   `tile::k_fold`'s f64 operations. The offsets cost one `smmla` pair per block:
//!   `M = Σ_p b_p · Σy_p` over the 8 sums of 32 activations, which the panel holds as
//!   `64·h + l` bytes, so `M = 64 · Σ b·h + Σ b·l`. `Q6_K`'s offset is `−32` on every code
//!   and shares the scale `d`, so its codes are stored as `u − 32` (they fit i8) and the
//!   one sum is `k_fold_merged`'s `S + M`.

use core::arch::aarch64::*;

use super::i8mm::smmla;
use super::i8mm_group::{by_tokens, q8_tile, store, TokenPairs, PAIRS};
use super::mm_expand;
use super::q8::ld;
use crate::simd::act::{BlockQ8K, BlockQ8_0};
use crate::simd::repack::{put_mm, repack_pq2_0_mm, repack_ptq1_0_mm, repack_q1_0_mm, repack_q8_0_mm, RepackFn, GROUP_BLOCK_BYTES, GROUP_ROWS, MM_CHUNK};
use crate::simd::wide::{wide_blocks, Expand, PanelBlock, PanelShape, TaskState, WideGroup, K_HEAD, UNIT, WIDE_ROWS};
use bfi_gguf::{
    unpack_q4_k, unpack_q5_k, unpack_q6_k, KUnpackFn, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, QK_K, TYPE_PQ2_0, TYPE_PTQ1_0,
    TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0,
};

/// Tokens per register tile of the table's q8 and k kernels, the fastest of 2, 4, 6 and 8 on
/// Neoverse N2 (`time_prefill_gmacs_by_register_tile_width`, CI run 51745503243, GMAC/s in L1:
/// `Q8_0` 84 / 89 / 88 / 93, `Q4_K` 79 / 89 / 88 / 86, `Q6_K` 83 / 95 / 90 / 86).
const Q8_TOKENS: usize = 8;
const K_TOKENS: usize = 4;

/// Fewest tokens for which packing a stored group beats its one-token kernel per token, on
/// two Neoverse N2 hosts and a V3 (run 51780109656, 3072x1024 and 9728x2560). One token less,
/// `Q8_0` is slower on both CPUs, and `Q4_K` and `Q6_K` on the N2.
const Q8_EXPAND_MIN_TOKENS: usize = 4;
const Q4_K_EXPAND_MIN_TOKENS: usize = 4;
const Q6_K_EXPAND_MIN_TOKENS: usize = 3;

/// Byte offsets inside a half's k block of `subs` scaled sub-blocks: `d[8]` (f32) first,
/// `m[8]`, the 8 offsets of 32 weights per row (mm order), the scales (i32, one vector
/// `[a, a, a', a']` per sub-block and row pair), the codes (mm order). With 16 sub-blocks
/// (`Q6_K`) no kernel reads `m` and the offsets, and nothing writes them.
pub(super) struct KBytes;
impl KBytes {
    pub(super) const M: usize = 4 * GROUP_ROWS;
    pub(super) const B: usize = 2 * Self::M;
    pub(super) const A: usize = Self::B + PAIRS * 16;
    pub(super) const fn codes(subs: usize) -> usize {
        Self::A + subs * PAIRS * 16
    }
    pub(super) const fn len(subs: usize) -> usize {
        Self::codes(subs) + QK_K * GROUP_ROWS
    }
}

/// The wide kernels, by type. SAFETY of the table: `super::prefill` returns it only after
/// it detected `i8mm`.
pub(super) static WIDE: [WideGroup; 7] = [
    WideGroup { type_id: TYPE_Q8_0, repack: |r, o| halves(repack_q8_0_mm, r, o), dot: q8_mm::<Q8_TOKENS>, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: 2 * GROUP_BLOCK_BYTES, expand: Some(Expand { expand: mm_expand::q8_0, min_tokens: Q8_EXPAND_MIN_TOKENS }) },
    WideGroup { type_id: TYPE_Q1_0, repack: |r, o| halves(repack_q1_0_mm, r, o), dot: q8_mm::<Q8_TOKENS>, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: 2 * GROUP_BLOCK_BYTES, expand: None },
    WideGroup { type_id: TYPE_PQ2_0, repack: |r, o| halves(repack_pq2_0_mm, r, o), dot: q8_mm::<Q8_TOKENS>, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: 2 * GROUP_BLOCK_BYTES, expand: None },
    WideGroup { type_id: TYPE_PTQ1_0, repack: |r, o| halves(repack_ptq1_0_mm, r, o), dot: q8_mm::<Q8_TOKENS>, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: 2 * GROUP_BLOCK_BYTES, expand: None },
    WideGroup { type_id: TYPE_Q4_K, repack: |r, o| halves(|r, o| repack_k_mm::<8>(r, BLOCK_Q4_K_BYTES, unpack_q4_k, 0, o), r, o), dot: k_mm::<8, K_TOKENS>, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: 2 * KBytes::len(8), expand: Some(Expand { expand: mm_expand::q4_k, min_tokens: Q4_K_EXPAND_MIN_TOKENS }) },
    WideGroup { type_id: TYPE_Q5_K, repack: |r, o| halves(|r, o| repack_k_mm::<8>(r, BLOCK_Q5_K_BYTES, unpack_q5_k, 0, o), r, o), dot: k_mm::<8, K_TOKENS>, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: 2 * KBytes::len(8), expand: None },
    WideGroup { type_id: TYPE_Q6_K, repack: |r, o| halves(|r, o| repack_k_mm::<16>(r, BLOCK_Q6_K_BYTES, unpack_q6_k, 32, o), r, o), dot: k_mm::<16, K_TOKENS>, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: 2 * KBytes::len(16), expand: Some(Expand { expand: mm_expand::q6_k, min_tokens: Q6_K_EXPAND_MIN_TOKENS }) },
];

/// The 16 rows as two 8-row groups of `repack`, one after the other.
fn halves(repack: RepackFn, rows: &[&[u8]], out: &mut [u8]) {
    let half = out.len() / 2;
    for (rows, out) in rows.chunks_exact(GROUP_ROWS).zip(out.chunks_exact_mut(half)) {
        repack(rows, out);
    }
}

/// 8 rows of a K-quant into [`KBytes`] blocks of `SUBS` scaled sub-blocks, `zero`
/// subtracted from every code.
fn repack_k_mm<const SUBS: usize>(rows: &[&[u8]], block_bytes: usize, unpack: KUnpackFn, zero: u8, out: &mut [u8]) {
    let nb = rows[0].len() / block_bytes;
    assert!(rows.iter().all(|r| r.len() == nb * block_bytes) && out.len() == nb * KBytes::len(SUBS), "k mm repack: rows of {} B into {} B", rows[0].len(), out.len());
    for (r, row) in rows.iter().enumerate() {
        for (blk, g) in row.chunks_exact(block_bytes).zip(out.chunks_exact_mut(KBytes::len(SUBS))) {
            let k = unpack(blk);
            g[4 * r..4 * r + 4].copy_from_slice(&k.d.to_le_bytes());
            if SUBS == 8 {
                g[KBytes::M + 4 * r..][..4].copy_from_slice(&k.m.to_le_bytes());
                // The 16-weight offsets come in equal pairs.
                let b: [u8; MM_CHUNK] = core::array::from_fn(|p| k.b[2 * p] as u8);
                put_mm(&mut g[KBytes::B..KBytes::A], r, &b);
            }
            for j in 0..SUBS {
                let a = i32::from(k.a[j * k.a.len() / SUBS]).to_le_bytes();
                let at = KBytes::A + (j * PAIRS + r / 2) * 16 + (r % 2) * 8;
                g[at..at + 4].copy_from_slice(&a);
                g[at + 4..at + 8].copy_from_slice(&a);
            }
            put_mm(&mut g[KBytes::codes(SUBS)..], r, &k.u.map(|u| u.wrapping_sub(zero)));
        }
    }
}

/// The panel's tokens from `t0`: what a tile kernel reads.
#[derive(Clone, Copy)]
struct Tile {
    panel: *const u32,
    /// The panel's tokens (its stride).
    tokens: usize,
    t0: usize,
}

impl TokenPairs for Tile {
    #[inline(always)]
    unsafe fn chunk(&self, b: usize, c: usize, k: usize, single: bool) -> int8x16_t {
        // SAFETY: the caller's.
        unsafe { pair(self.panel.add((b * <BlockQ8_0 as PanelBlock>::WORDS + <BlockQ8_0 as PanelBlock>::LEAD) * self.tokens + (c * self.tokens + self.t0 + 2 * k) * UNIT), single) }
    }
    #[inline(always)]
    unsafe fn scales(&self, b: usize, k: usize, single: bool) -> float32x2_t {
        // SAFETY: the caller's.
        unsafe { scales(self.panel.add(b * <BlockQ8_0 as PanelBlock>::WORDS * self.tokens + self.t0 + 2 * k), single) }
    }
}

/// Call `$tile::<pairs, odd, $g..>` for every half and every `$w` tokens of a panel.
macro_rules! each_tile {
    ($tile:ident::<$($g:ident),*>, $w:ident, $nb:expr, $packed:ident, $panel:ident, $out:ident) => {{
        let (half, tokens) = ($packed.len() / 2, $out.len());
        for (h, packed) in $packed.chunks_exact(half.max(1)).enumerate() {
            for t0 in (0..tokens).step_by($w) {
                let at = Tile { panel: $panel.as_ptr(), tokens, t0 };
                let out = &mut $out[t0..(t0 + $w).min(tokens)];
                // SAFETY: only `WIDE` and tests that detected `i8mm` hold the callers;
                // `wide_blocks` checked both slices against `$nb` and `tokens`.
                unsafe { by_tokens!(out.len(), $tile::<$($g),*>(packed.as_ptr(), $nb, &at, h * GROUP_ROWS, out)) }
            }
        }
    }};
}

/// The q8 [`crate::simd::wide::WideFn`], `W` tokens per register tile.
pub(super) fn q8_mm<const W: usize>(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
    let nb = wide_blocks::<BlockQ8_0>(packed, 2 * GROUP_BLOCK_BYTES, panel, out.len());
    each_tile!(q8_tile::<WIDE_ROWS, Tile>, W, nb, packed, panel, out);
}

/// The k [`crate::simd::wide::WideFn`] over `SUBS` scaled sub-blocks (16: offsets merged).
pub(super) fn k_mm<const SUBS: usize, const W: usize>(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
    let nb = wide_blocks::<BlockQ8K>(packed, 2 * KBytes::len(SUBS), panel, out.len());
    each_tile!(k_tile::<SUBS>, W, nb, packed, panel, out);
}

/// Two tokens' neighbouring units at `p`; with `single`, the one token's unit twice.
/// SAFETY (caller): 16 readable bytes at `p` (8 with `single`).
#[inline(always)]
unsafe fn pair(p: *const u32, single: bool) -> int8x16_t {
    // SAFETY: the caller's.
    unsafe {
        if single {
            vreinterpretq_s8_s64(vdupq_n_s64(p.cast::<i64>().read_unaligned()))
        } else {
            ld(p.cast())
        }
    }
}

/// Two tokens' scales at `p` (one's twice with `single`). SAFETY (caller): as [`pair`],
/// 8 bytes (4 with `single`).
#[inline(always)]
unsafe fn scales(p: *const u32, single: bool) -> float32x2_t {
    // SAFETY: the caller's.
    unsafe {
        if single {
            vdup_n_f32(f32::from_bits(p.read_unaligned()))
        } else {
            vld1_f32(p.cast())
        }
    }
}

/// The k kernel: as [`q8_tile`], over [`KBytes`] blocks of `SUBS` scaled sub-blocks.
/// SAFETY (caller): as [`q8_tile`].
#[target_feature(enable = "neon,i8mm")]
unsafe fn k_tile<const P: usize, const ODD: bool, const SUBS: usize>(packed: *const u8, blocks: usize, at: &Tile, row: usize, out: &mut [[f32; WIDE_ROWS]]) {
    // Without `Q6_K`'s shared scale the offsets fold on their own.
    let offsets = SUBS == 8;
    let steps = QK_K / MM_CHUNK / SUBS;
    // Row pair q's two rows by token pair k: `acc[k][q] = [r·(t, t'), r'·(t, t')]`.
    let mut acc = [[[vdupq_n_f64(0.0); 2]; PAIRS]; P];
    for b in 0..blocks {
        // SAFETY (whole block): as `q8_tile`, with `KBytes::len(SUBS)` bytes at g.
        unsafe {
            let g = packed.add(b * KBytes::len(SUBS));
            let y = at.panel.add(b * <BlockQ8K as PanelBlock>::WORDS * at.tokens);
            // Unit u of the tile's token pair k (the sums' 2 units, then the codes).
            let unit = |u: usize, k: usize| pair(y.add(at.tokens + (u * at.tokens + at.t0 + 2 * k) * UNIT), ODD && k + 1 == P);
            let mut s = [[vdupq_n_s32(0); PAIRS]; P];
            for j in 0..SUBS {
                let mut x = [[vdupq_n_s32(0); PAIRS]; P];
                for c in j * steps..(j + 1) * steps {
                    let w: [int8x16_t; PAIRS] = core::array::from_fn(|q| ld(g.add(KBytes::codes(SUBS) + (c * PAIRS + q) * 16).cast()));
                    for (k, x) in x.iter_mut().enumerate() {
                        let yv = unit((K_HEAD - 1) / UNIT + c, k);
                        for (x, &w) in x.iter_mut().zip(&w) {
                            *x = smmla(*x, w, yv);
                        }
                    }
                }
                for q in 0..PAIRS {
                    let a = vld1q_s32(g.add(KBytes::A + (j * PAIRS + q) * 16).cast());
                    for (s, x) in s.iter_mut().zip(&x) {
                        s[q] = vmlaq_s32(s[q], x[q], a);
                    }
                }
            }
            let row_scales = |at: usize| -> [float64x2_t; PAIRS] { core::array::from_fn(|q| vcvt_f64_f32(vld1_f32(g.add(at + 8 * q).cast()))) };
            let (d, m) = (row_scales(0), row_scales(KBytes::M));
            for (k, (acc, s)) in acc.iter_mut().zip(&s).enumerate() {
                let dy = vcvt_f64_f32(scales(y.add(at.t0 + 2 * k), ODD && k + 1 == P));
                let (sums_h, sums_l) = (unit(0, k), unit(1, k));
                for q in 0..PAIRS {
                    let sv = widen_pair(s[q]);
                    acc[q][0] = vfmaq_f64(acc[q][0], vmulq_laneq_f64::<0>(dy, d[q]), sv[0]);
                    acc[q][1] = vfmaq_f64(acc[q][1], vmulq_laneq_f64::<1>(dy, d[q]), sv[1]);
                    if offsets {
                        let b = ld(g.add(KBytes::B + 16 * q).cast());
                        let mv = widen_pair(smmla(vshlq_n_s32::<6>(smmla(vdupq_n_s32(0), b, sums_h)), b, sums_l));
                        acc[q][0] = vfmaq_f64(acc[q][0], vmulq_laneq_f64::<0>(dy, m[q]), mv[0]);
                        acc[q][1] = vfmaq_f64(acc[q][1], vmulq_laneq_f64::<1>(dy, m[q]), mv[1]);
                    }
                }
            }
        }
    }
    // Each lane rounded to f32 once.
    store(out, row, &acc.map(|a| a.map(|[lo, hi]| vcvt_high_f32_f64(vcvt_f32_f64(lo), hi))));
}

/// 4 i32 lanes as two f64 pairs, exactly.
#[inline(always)]
fn widen_pair(v: int32x4_t) -> [float64x2_t; 2] {
    // SAFETY: baseline NEON.
    unsafe { [vcvtq_f64_s64(vmovl_s32(vget_low_s32(v))), vcvtq_f64_s64(vmovl_high_s32(v))] }
}

#[cfg(test)]
#[path = "mm_wide_tests.rs"]
mod tests;
