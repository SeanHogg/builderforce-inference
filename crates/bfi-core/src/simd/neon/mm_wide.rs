//! `smmla` 16-row group kernels (`crate::simd::wide`, `FEAT_I8MM`): 16 repacked weight
//! rows × a token panel, two rows and two tokens per instruction.
//!
//! A group is two 8-row halves, one after the other, each in the mm layout
//! (`simd::repack::put_mm`: per 8-byte chunk, four row pairs of 16 bytes). A half meets
//! [`TOKENS`] tokens at a time, so its sums (one register per row pair and token pair)
//! stay in registers. Lanes are `[r·t, r·t', r'·t, r'·t']` from the first multiply to the
//! last fold; only the final store regroups them by token. An odd last token is
//! multiplied against itself and the duplicate column dropped ([`pair`]).
//!
//! Every lane is the 1-row tile's exact integer, and the folds are its float operations
//! in its order, so the outputs are the tile's bit for bit:
//! - **q8** ([`q8_tile`]): `acc = fma(d_w · d_y, Σ w·y, acc)` per 32 weights.
//! - **k** ([`k_tile`]), layout [`KBytes`]: `S = Σ_j a_j · Σ u·y` with ONE i32 multiply per
//!   sub-block that shares a scale (32 weights for `Q4_K` / `Q5_K`, 16 for `Q6_K`), then
//!   `tile::k_fold`'s f64 operations. The offsets cost one `smmla` pair per block:
//!   `M = Σ_p b_p · Σy_p` over the 8 sums of 32 activations, which the panel holds as
//!   `64·h + l` bytes, so `M = 64 · Σ b·h + Σ b·l`. `Q6_K`'s offset is `−32` on every code
//!   and shares the scale `d`, so its codes are stored as `u − 32` (they fit i8) and the
//!   one sum is `k_fold_merged`'s `S + M`.

use core::arch::aarch64::*;

use super::i8mm::smmla;
use super::q8::ld;
use crate::simd::act::{BlockQ8K, BlockQ8_0};
use crate::simd::repack::{put_mm, repack_pq2_0_mm, repack_ptq1_0_mm, repack_q1_0_mm, repack_q8_0_mm, RepackFn, GROUP_BLOCK_BYTES, GROUP_ELEMS, GROUP_ROWS, MM_CHUNK};
use crate::simd::wide::{wide_blocks, Acts, PanelBlock, WideGroup, K_HEAD, UNIT, WIDE_ROWS, WIDE_TOKENS};
use bfi_gguf::{
    unpack_q4_k, unpack_q5_k, unpack_q6_k, KUnpackFn, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, QK_K, TYPE_PQ2_0, TYPE_PTQ1_0,
    TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0,
};

/// Row pairs per half.
const PAIRS: usize = GROUP_ROWS / 2;
/// Tokens per register tile in the table's kernels.
const TOKENS: usize = 4;

/// Byte offsets inside a half's k block of `subs` scaled sub-blocks: `d[8]` (f32) first,
/// `m[8]`, the 8 offsets of 32 weights per row (mm order), the scales (i32, one vector
/// `[a, a, a', a']` per sub-block and row pair), the codes (mm order).
struct KBytes;
impl KBytes {
    const M: usize = 4 * GROUP_ROWS;
    const B: usize = 2 * Self::M;
    const A: usize = Self::B + PAIRS * 16;
    const fn codes(subs: usize) -> usize {
        Self::A + subs * PAIRS * 16
    }
    const fn len(subs: usize) -> usize {
        Self::codes(subs) + QK_K * GROUP_ROWS
    }
}

/// The wide kernels, by type. SAFETY of the table: `super::prefill` returns it only after
/// it detected `i8mm`.
pub(super) static WIDE: [WideGroup; 7] = [
    WideGroup { type_id: TYPE_Q8_0, repack: |r, o| halves(repack_q8_0_mm, r, o), dot: q8_mm::<TOKENS>, group_bytes: 2 * GROUP_BLOCK_BYTES, tokens: WIDE_TOKENS, acts: Acts::Panel },
    WideGroup { type_id: TYPE_Q1_0, repack: |r, o| halves(repack_q1_0_mm, r, o), dot: q8_mm::<TOKENS>, group_bytes: 2 * GROUP_BLOCK_BYTES, tokens: WIDE_TOKENS, acts: Acts::Panel },
    WideGroup { type_id: TYPE_PQ2_0, repack: |r, o| halves(repack_pq2_0_mm, r, o), dot: q8_mm::<TOKENS>, group_bytes: 2 * GROUP_BLOCK_BYTES, tokens: WIDE_TOKENS, acts: Acts::Panel },
    WideGroup { type_id: TYPE_PTQ1_0, repack: |r, o| halves(repack_ptq1_0_mm, r, o), dot: q8_mm::<TOKENS>, group_bytes: 2 * GROUP_BLOCK_BYTES, tokens: WIDE_TOKENS, acts: Acts::Panel },
    WideGroup { type_id: TYPE_Q4_K, repack: |r, o| halves(|r, o| repack_k_mm::<8>(r, BLOCK_Q4_K_BYTES, unpack_q4_k, 0, o), r, o), dot: k_mm::<8, TOKENS>, group_bytes: 2 * KBytes::len(8), tokens: WIDE_TOKENS, acts: Acts::Panel },
    WideGroup { type_id: TYPE_Q5_K, repack: |r, o| halves(|r, o| repack_k_mm::<8>(r, BLOCK_Q5_K_BYTES, unpack_q5_k, 0, o), r, o), dot: k_mm::<8, TOKENS>, group_bytes: 2 * KBytes::len(8), tokens: WIDE_TOKENS, acts: Acts::Panel },
    WideGroup { type_id: TYPE_Q6_K, repack: |r, o| halves(|r, o| repack_k_mm::<16>(r, BLOCK_Q6_K_BYTES, unpack_q6_k, 32, o), r, o), dot: k_mm::<16, TOKENS>, group_bytes: 2 * KBytes::len(16), tokens: WIDE_TOKENS, acts: Acts::Panel },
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
            g[KBytes::M + 4 * r..][..4].copy_from_slice(&k.m.to_le_bytes());
            // The 16-weight offsets come in equal pairs where they are used (`SUBS == 8`).
            let b: [u8; MM_CHUNK] = core::array::from_fn(|p| k.b[2 * p] as u8);
            put_mm(&mut g[KBytes::B..KBytes::A], r, &b);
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

/// One half of a group against the panel's tokens from `t0`: what a tile kernel reads.
#[derive(Clone, Copy)]
struct Tile {
    packed: *const u8,
    panel: *const u32,
    /// Activation blocks, and the panel's tokens (its stride).
    blocks: usize,
    tokens: usize,
    t0: usize,
}

/// Call `$tile::<$g.., pairs, odd>` for every half and every `$w` tokens of a panel.
macro_rules! each_tile {
    ($tile:ident<$($g:ident)?>, $w:ident, $nb:expr, $packed:ident, $panel:ident, $out:ident) => {{
        let (half, tokens) = ($packed.len() / 2, $out.len());
        for (h, packed) in $packed.chunks_exact(half.max(1)).enumerate() {
            for t0 in (0..tokens).step_by($w) {
                let at = Tile { packed: packed.as_ptr(), panel: $panel.as_ptr(), blocks: $nb, tokens, t0 };
                let n = (tokens - t0).min($w);
                let out = &mut $out[t0..t0 + n];
                // SAFETY: only `WIDE` and tests that detected `i8mm` hold the callers;
                // `wide_blocks` checked both slices against `$nb` and `tokens`.
                unsafe {
                    match n {
                        1 => $tile::<$($g,)? 1, true>(at, h, out),
                        2 => $tile::<$($g,)? 1, false>(at, h, out),
                        3 => $tile::<$($g,)? 2, true>(at, h, out),
                        4 => $tile::<$($g,)? 2, false>(at, h, out),
                        5 => $tile::<$($g,)? 3, true>(at, h, out),
                        6 => $tile::<$($g,)? 3, false>(at, h, out),
                        7 => $tile::<$($g,)? 4, true>(at, h, out),
                        8 => $tile::<$($g,)? 4, false>(at, h, out),
                        n => panic!("mm tile of {n} tokens"),
                    }
                }
            }
        }
    }};
}

/// The q8 [`crate::simd::wide::WideFn`], `W` tokens per register tile.
pub(super) fn q8_mm<const W: usize>(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
    let nb = wide_blocks::<BlockQ8_0>(packed, 2 * GROUP_BLOCK_BYTES, panel, out.len());
    each_tile!(q8_tile<>, W, nb, packed, panel, out);
}

/// The k [`crate::simd::wide::WideFn`] over `SUBS` scaled sub-blocks (16: offsets merged).
pub(super) fn k_mm<const SUBS: usize, const W: usize>(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
    let nb = wide_blocks::<BlockQ8K>(packed, 2 * KBytes::len(SUBS), panel, out.len());
    each_tile!(k_tile<SUBS>, W, nb, packed, panel, out);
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

/// Store a tile's lanes, regrouped by token, as half `h`'s rows.
#[inline(always)]
fn store<const P: usize, const ODD: bool>(out: &mut [[f32; WIDE_ROWS]], h: usize, acc: &[[float32x4_t; PAIRS]; P]) {
    for (out, a) in out.chunks_mut(2).zip(acc) {
        for i in 0..2 {
            let at = h * GROUP_ROWS + 4 * i;
            // SAFETY: `at + 4 <= 16`; baseline NEON.
            unsafe {
                vst1q_f32(out[0][at..at + 4].as_mut_ptr(), vuzp1q_f32(a[2 * i], a[2 * i + 1]));
                if let Some(second) = out.get_mut(1) {
                    vst1q_f32(second[at..at + 4].as_mut_ptr(), vuzp2q_f32(a[2 * i], a[2 * i + 1]));
                }
            }
        }
    }
}

/// The q8 kernel: 8 rows × `P` token pairs, the last a single token with `ODD`.
/// SAFETY (caller): `i8mm`; `at.packed` holds `at.blocks` group blocks, `at.panel` as many
/// panel blocks of `at.tokens` tokens, and the tile's tokens are among them.
#[target_feature(enable = "neon,i8mm")]
unsafe fn q8_tile<const P: usize, const ODD: bool>(at: Tile, h: usize, out: &mut [[f32; WIDE_ROWS]]) {
    let mut acc = [[vdupq_n_f32(0.0); PAIRS]; P];
    for b in 0..at.blocks {
        // SAFETY (whole block): group block b is `GROUP_BLOCK_BYTES` at g, panel block b
        // `WORDS · tokens` words at y (the caller's contract).
        unsafe {
            let g = at.packed.add(b * GROUP_BLOCK_BYTES);
            let y = at.panel.add(b * <BlockQ8_0 as PanelBlock>::WORDS * at.tokens);
            let units = y.add(<BlockQ8_0 as PanelBlock>::LEAD * at.tokens);
            let mut s = [[vdupq_n_s32(0); PAIRS]; P];
            for c in 0..GROUP_ELEMS / MM_CHUNK {
                let w: [int8x16_t; PAIRS] = core::array::from_fn(|q| ld(g.add(4 * GROUP_ROWS + (c * PAIRS + q) * 16).cast()));
                for (k, s) in s.iter_mut().enumerate() {
                    let yv = pair(units.add((c * at.tokens + at.t0 + 2 * k) * UNIT), ODD && k + 1 == P);
                    for (s, &w) in s.iter_mut().zip(&w) {
                        *s = smmla(*s, w, yv);
                    }
                }
            }
            let (d0, d1) = (vld1q_f32(g.cast()), vld1q_f32(g.add(16).cast()));
            let d = [vzip1q_f32(d0, d0), vzip2q_f32(d0, d0), vzip1q_f32(d1, d1), vzip2q_f32(d1, d1)];
            for (k, (acc, s)) in acc.iter_mut().zip(&s).enumerate() {
                let dy = scales(y.add(at.t0 + 2 * k), ODD && k + 1 == P);
                let dy = vcombine_f32(dy, dy);
                for q in 0..PAIRS {
                    acc[q] = vfmaq_f32(acc[q], vmulq_f32(d[q], dy), vcvtq_f32_s32(s[q]));
                }
            }
        }
    }
    store::<P, ODD>(out, h, &acc);
}

/// The k kernel: as [`q8_tile`], over [`KBytes`] blocks of `SUBS` scaled sub-blocks.
/// SAFETY (caller): as [`q8_tile`].
#[target_feature(enable = "neon,i8mm")]
unsafe fn k_tile<const SUBS: usize, const P: usize, const ODD: bool>(at: Tile, h: usize, out: &mut [[f32; WIDE_ROWS]]) {
    // Without `Q6_K`'s shared scale the offsets fold on their own.
    let offsets = SUBS == 8;
    let steps = QK_K / MM_CHUNK / SUBS;
    // Row pair q's two rows by token pair k: `acc[k][q] = [r·(t, t'), r'·(t, t')]`.
    let mut acc = [[[vdupq_n_f64(0.0); 2]; PAIRS]; P];
    for b in 0..at.blocks {
        // SAFETY (whole block): as `q8_tile`, with `KBytes::len(SUBS)` bytes at g.
        unsafe {
            let g = at.packed.add(b * KBytes::len(SUBS));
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
    store::<P, ODD>(out, h, &acc.map(|a| a.map(|[lo, hi]| vcvt_high_f32_f64(vcvt_f32_f64(lo), hi))));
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
