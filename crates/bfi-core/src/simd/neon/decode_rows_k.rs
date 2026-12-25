//! NEON K-quant passes of the decode kernel ([`crate::simd::decode_rows`]): eight rows ·
//! one `Q8_K` activation row, for `Q4_K` ([`Q4K`]) and `Q6_K` ([`Q6K`]), generic over
//! the byte dot ([`I8Dot`]: `sdot` or `smull`). [`pass`] is the one loop; each format
//! supplies only one row's exact integer sums of one super-block ([`KRowSums`]), built
//! from the very helpers the 1-row tile runs (`super::kquant`: `q45_values` /
//! `q45_dot`, `q6_values` / `q6_dot`, the mins and offset `bsums` products).
//!
//! Per super-block the pass reduces the eight rows' `S` (and `M`) lane sums in one
//! pairwise-add tree each (`super::decode_rows::row_totals`) and folds them into eight
//! f64 accumulators (four `float64x2_t`): per lane `acc = fma(d·d_y, S, acc)`, then
//! `acc = fma(m·d_y, M, acc)` with `m = −dmin` (`Q4_K`), or one `fma` over `S + M`
//! (`Q6_K`, `tile::k_fold_merged`). These are `tile::k_fold`'s IEEE operations, in its
//! order, per row, so every row equals the 1-row tile (and the group kernel) bit for
//! bit; the integers are exact either way.

use core::arch::aarch64::*;
use core::marker::PhantomData;

use bfi_gguf::unpack_scale_min_k4;

use super::decode_rows::{row_scales, row_totals};
use super::idot::{I8Dot, Mull, Sdot};
use super::kquant::{q45_dot, q45_min_sums, q45_mins, q45_values, q6_dot, q6_offset_sums, q6_scales, q6_values};
use crate::simd::act::BlockQ8K;
use crate::simd::decode_rows::{self as dr, Format, Pass, PASS_ROWS};

/// One K-quant format's exact integer sums of one row's super-block, in 4 i32 lanes.
pub(super) trait KRowSums {
    const FORMAT: &'static Format;
    /// The lanes summing to the block's `S` (`.0`) and `M` (`.1`) with `y` (for a format
    /// without mins, `FORMAT.min == None`, `.0` already holds `S + M` and `.1` is unused).
    /// SAFETY (caller): the CPU supports `D`; a whole block of `FORMAT` at `blk`.
    unsafe fn sums<D: I8Dot>(blk: *const u8, y: &BlockQ8K) -> (int32x4_t, int32x4_t);
}

/// The NEON K-quant pass of format `R` on byte dot `D`, as a table registers it
/// (`decode_rows::entry`): `NeonK<R, Mull>` in the baseline table, `NeonK<R, Sdot>` in
/// the `dotprod` one.
pub(super) struct NeonK<R, D>(PhantomData<(R, D)>);

impl<R: KRowSums> Pass for NeonK<R, Mull> {
    const FORMAT: &'static Format = R::FORMAT;
    type Act = BlockQ8K;
    /// SAFETY (caller): [`Pass::pass`]'s shape (NEON is baseline on aarch64).
    unsafe fn pass(rows: &[&[u8]; PASS_ROWS], _ysum: &[i32], xs: &[BlockQ8K]) -> [f32; PASS_ROWS] {
        // SAFETY: forwarded from the caller.
        unsafe { pass::<R, Mull>(rows, xs) }
    }
}

impl<R: KRowSums> Pass for NeonK<R, Sdot> {
    const FORMAT: &'static Format = R::FORMAT;
    type Act = BlockQ8K;
    /// SAFETY (caller): `dotprod` present (the table is installed only after it was
    /// detected), plus [`Pass::pass`]'s shape.
    unsafe fn pass(rows: &[&[u8]; PASS_ROWS], _ysum: &[i32], xs: &[BlockQ8K]) -> [f32; PASS_ROWS] {
        // SAFETY: forwarded from the caller.
        unsafe { pass_sdot::<R>(rows, xs) }
    }
}

/// [`pass`] on `sdot`, compiled with `dotprod` on so the instruction inlines.
/// SAFETY (caller): `dotprod` present, plus [`pass`]'s contract.
#[target_feature(enable = "dotprod")]
unsafe fn pass_sdot<P: KRowSums>(rows: &[&[u8]; PASS_ROWS], xs: &[BlockQ8K]) -> [f32; PASS_ROWS] {
    // SAFETY: forwarded from the caller.
    unsafe { pass::<P, Sdot>(rows, xs) }
}

/// `acc = fma(w · d_y, v, acc)` per row lane in f64 (rows `2q`, `2q + 1` in `acc[q]`;
/// `w`, `v` rows 0..4 and 4..8): both widen exactly, so each lane is `tile::k_fold`'s
/// operation.
#[inline(always)]
fn fold(acc: &mut [float64x2_t; 4], w: [float32x4_t; 2], dy: float64x2_t, v: [int32x4_t; 2]) {
    // SAFETY: baseline NEON.
    unsafe {
        for (q, acc) in acc.iter_mut().enumerate() {
            let (w, v) = (w[q / 2], v[q / 2]);
            let (w, v) = if q % 2 == 0 {
                (vcvt_f64_f32(vget_low_f32(w)), vcvtq_f64_s64(vmovl_s32(vget_low_s32(v))))
            } else {
                (vcvt_high_f64_f32(w), vcvtq_f64_s64(vmovl_high_s32(v)))
            };
            *acc = vfmaq_f64(*acc, vmulq_f64(w, dy), v);
        }
    }
}

/// SAFETY (caller): the CPU supports `D`; each row is `xs.len()` whole blocks of
/// `P::FORMAT` (one `Q8_K` block per weight block).
#[inline(always)]
unsafe fn pass<P: KRowSums, D: I8Dot>(rows: &[&[u8]; PASS_ROWS], xs: &[BlockQ8K]) -> [f32; PASS_ROWS] {
    let f = P::FORMAT;
    let nb = xs.len();
    debug_assert!(f.subs == 1 && rows.iter().all(|r| r.len() == nb * f.block_bytes));
    let ptr: [*const u8; PASS_ROWS] = core::array::from_fn(|r| rows[r].as_ptr());
    // SAFETY: block `b` is inside every row and `b < xs.len()` (caller); the scale
    // offsets are inside the block (`Format`); the caller guarantees `D`.
    unsafe {
        let mut acc = [vdupq_n_f64(0.0); 4];
        for b in 0..nb {
            let off = b * f.block_bytes;
            let y = xs.get_unchecked(b);
            // Row r's lane sums. A macro, not a closure: `sdot` must inline with
            // `dotprod` on.
            macro_rules! r {
                ($r:expr) => {
                    P::sums::<D>(ptr[$r].add(off), y)
                };
            }
            let (s0, m0) = r!(0);
            let (s1, m1) = r!(1);
            let (s2, m2) = r!(2);
            let (s3, m3) = r!(3);
            let (s4, m4) = r!(4);
            let (s5, m5) = r!(5);
            let (s6, m6) = r!(6);
            let (s7, m7) = r!(7);
            let dy = vdupq_n_f64(f64::from(y.d));
            fold(&mut acc, row_scales(&ptr, off + f.scale), dy, row_totals([s0, s1, s2, s3, s4, s5, s6, s7]));
            if let Some(min) = f.min {
                // m = −dmin: the negation is exact (as the tile's `-f16_at`).
                let [m_lo, m_hi] = row_scales(&ptr, off + min);
                let m = [vnegq_f32(m_lo), vnegq_f32(m_hi)];
                fold(&mut acc, m, dy, row_totals([m0, m1, m2, m3, m4, m5, m6, m7]));
            }
        }
        // Each lane rounded to f32 once (`tile::k_round`).
        let mut out = [0.0f32; PASS_ROWS];
        vst1q_f32(out.as_mut_ptr(), vcvt_high_f32_f64(vcvt_f32_f64(acc[0]), acc[1]));
        vst1q_f32(out.as_mut_ptr().add(4), vcvt_high_f32_f64(vcvt_f32_f64(acc[2]), acc[3]));
        out
    }
}

/// `Q4_K`: `S = Σ_g a·Σ u·y` over the four 64-weight groups, `M = Σ_j min_j · Σ y`.
pub(super) struct Q4K;

impl KRowSums for Q4K {
    const FORMAT: &'static Format = &dr::Q4_K;
    #[inline(always)]
    unsafe fn sums<D: I8Dot>(blk: *const u8, y: &BlockQ8K) -> (int32x4_t, int32x4_t) {
        // SAFETY: the caller guarantees `D` and the whole 144-byte block: scales at
        // 4..16, codes at 16..144.
        unsafe {
            let (sc, mn) = unpack_scale_min_k4(core::slice::from_raw_parts(blk.add(4), 12));
            let qs = blk.add(dr::Q4_K.codes);
            let mut qh = [vdupq_n_u8(0); 2];
            let mut s = vdupq_n_s32(0);
            for g in 0..4 {
                let v = q45_values::<false>(qs, &mut qh, g);
                s = q45_dot::<D>(s, &v, &sc, y, g);
            }
            (s, q45_min_sums(q45_mins(&mn), y))
        }
    }
}

/// `Q6_K`: `S + M = Σ sc·q·y − 32 · Σ sc · bsum` as one integer (the tile's merge).
pub(super) struct Q6K;

impl KRowSums for Q6K {
    const FORMAT: &'static Format = &dr::Q6_K;
    #[inline(always)]
    unsafe fn sums<D: I8Dot>(blk: *const u8, y: &BlockQ8K) -> (int32x4_t, int32x4_t) {
        // SAFETY: the caller guarantees `D` and the whole 210-byte block.
        unsafe {
            let sc = q6_scales(blk);
            let mut s = vdupq_n_s32(0);
            for n in 0..2 {
                for h in 0..2 {
                    s = q6_dot::<D>(s, &q6_values(blk, n, h), &sc, y, n, h);
                }
            }
            (vsubq_s32(s, vshlq_n_s32::<5>(q6_offset_sums(&sc, y))), vdupq_n_s32(0))
        }
    }
}
