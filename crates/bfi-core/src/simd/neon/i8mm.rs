//! The `Q8_0` decode pass ([`crate::simd::decode_rows`]) on `smmla` (`FEAT_I8MM`,
//! Armv8.6, on Neoverse N2 / V1 / V2): eight rows · one `Q8_0` activation row, through
//! the same NEON pass loop as the `sdot` pass (`super::decode_rows::pass`), so only the
//! 8-row integer dot of one 32-weight block differs ([`Q8Mmla`]).
//!
//! `smmla Vd.4s, Vn.16b, Vm.16b` adds the 2×2 int32 product of the 2×8 int8 matrix in
//! `Vn` (row `i` = bytes `8i..8i+8`) and the 8×2 matrix in `Vm` (column `j` = bytes
//! `8j..8j+8`): `d[2i + j] += Σ_k n[8i + k] · m[8j + k]`. One token gives one activation
//! column, so the pass puts it in both columns of `Vm` (`[y_c, y_c]` per 8-byte chunk
//! `c`, built once per block and shared by all four row pairs) and two rows' chunk `c`
//! in `Vn` (`zip1/zip2.2d` of the rows' 16-byte loads). Four `smmla` per pair and block
//! leave `[Σ r0·y, Σ r0·y, Σ r1·y, Σ r1·y]`: every lane is a whole row total, so the
//! `sdot` pass's pairwise-add tree is replaced by one `uzp1.4s` per four rows.
//!
//! Useful multiply-adds per instruction are the same as `sdot`'s (16 of `smmla`'s 32;
//! the duplicate column is the one-token cost), so this variant trades the reduction
//! tree for the weight zips. The layout that removes the zips is a load-time repack
//! (rows interleaved per 8-byte chunk, see the AI-15 report); it is not wired here.
//!
//! `smmla` is inline asm, like `sdot` (`super::idot`): the `vmmlaq_s32` intrinsic is
//! behind the unstable `stdarch_neon_i8mm` feature.

use core::arch::aarch64::*;

use super::decode_rows::{pass, RowsDot};
use super::idot::{I8Dot, Mull};
use super::q8::ld;
use crate::simd::act::BlockQ8_0;
use crate::simd::decode_rows::{self as dr, Format, Pass, PASS_ROWS};

/// `acc + Vn · Vm` as 2×8 by 8×2 int8 matrices (lane `2i + j` = row `i` of `n` · column
/// `j` of `m`, 8 bytes each), exact in i32.
/// SAFETY (caller): the CPU has `i8mm`.
#[inline]
#[target_feature(enable = "i8mm")]
pub(super) unsafe fn smmla(mut acc: int32x4_t, n: int8x16_t, m: int8x16_t) -> int32x4_t {
    // SAFETY: `smmla` only reads its vector operands and writes `acc`; `i8mm` is enabled
    // for this function.
    unsafe {
        core::arch::asm!(
            "smmla {acc:v}.4s, {n:v}.16b, {m:v}.16b",
            acc = inout(vreg) acc,
            n = in(vreg) n,
            m = in(vreg) m,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// `[x_lo, x_lo]` and `[x_hi, x_hi]`: each 8-byte half of `x` in both `smmla` columns.
#[inline(always)]
fn dup_halves(x: int8x16_t) -> (int8x16_t, int8x16_t) {
    // SAFETY: baseline NEON.
    unsafe {
        let d = vreinterpretq_s64_s8(x);
        (vreinterpretq_s8_s64(vzip1q_s64(d, d)), vreinterpretq_s8_s64(vzip2q_s64(d, d)))
    }
}

/// Two rows' 16 bytes `a`, `b` as `smmla` row pairs: `([a_lo, b_lo], [a_hi, b_hi])`.
#[inline(always)]
fn zip_rows(a: int8x16_t, b: int8x16_t) -> (int8x16_t, int8x16_t) {
    // SAFETY: baseline NEON.
    unsafe {
        let (a, b) = (vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b));
        (vreinterpretq_s8_s64(vzip1q_s64(a, b)), vreinterpretq_s8_s64(vzip2q_s64(a, b)))
    }
}

/// `Q8_0` on `smmla`: the codes dot the activations directly (no `Σy`), two rows per
/// `smmla`. The pass's byte dot `D` is not used (the dot here is `smmla` whatever it is).
pub(super) struct Q8Mmla;

impl RowsDot for Q8Mmla {
    const FORMAT: &'static Format = &dr::Q8_0;
    type Consts = ();

    #[inline(always)]
    unsafe fn consts() {}

    #[inline(always)]
    unsafe fn dots<D: I8Dot>(
        ptr: &[*const u8; PASS_ROWS],
        off: usize,
        y: (int8x16_t, int8x16_t),
        _ysum: i32,
        _: (),
    ) -> [int32x4_t; 2] {
        // SAFETY: the caller guarantees `i8mm` and each row's 32 codes at `off`.
        unsafe {
            // The activation's four 8-byte chunks, each in both columns.
            let (y0, y1) = dup_halves(y.0);
            let (y2, y3) = dup_halves(y.1);
            // Rows r, r + 1: `[Σ r·y, Σ r·y, Σ (r+1)·y, Σ (r+1)·y]`. A macro, not a
            // closure: `smmla` must inline with `i8mm` on.
            macro_rules! pair {
                ($r:expr) => {{
                    let a = ptr[$r].add(off).cast::<i8>();
                    let b = ptr[$r + 1].add(off).cast::<i8>();
                    let (a0, a1) = (ld(a), ld(a.add(16)));
                    let (b0, b1) = (ld(b), ld(b.add(16)));
                    let ((n0, n1), (n2, n3)) = (zip_rows(a0, b0), zip_rows(a1, b1));
                    let mut acc = smmla(vdupq_n_s32(0), n0, y0);
                    acc = smmla(acc, n1, y1);
                    acc = smmla(acc, n2, y2);
                    smmla(acc, n3, y3)
                }};
            }
            let (p0, p1, p2, p3) = (pair!(0), pair!(2), pair!(4), pair!(6));
            // Even lanes: rows 0..4 and 4..8 in order.
            [vuzp1q_s32(p0, p1), vuzp1q_s32(p2, p3)]
        }
    }
}

/// The `smmla` `Q8_0` pass, as a table registers it (`decode_rows::entry`), in a table
/// installed only after `i8mm` was detected.
pub(super) struct NeonI8mm;

impl Pass for NeonI8mm {
    const FORMAT: &'static Format = &dr::Q8_0;
    type Act = BlockQ8_0;
    /// SAFETY (caller): `i8mm` present (the table is installed only after it was
    /// detected), plus [`Pass::pass`]'s shape.
    unsafe fn pass(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
        // SAFETY: forwarded from the caller.
        unsafe { pass_i8mm(rows, ysum, xs) }
    }
}

/// The shared pass on [`Q8Mmla`], compiled with `i8mm` on so `smmla` inlines. `Mull` is
/// the baseline byte dot the pass is generic over; [`Q8Mmla`] does not call it.
/// SAFETY (caller): `i8mm` present, plus the pass's contract.
#[target_feature(enable = "i8mm")]
unsafe fn pass_i8mm(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
    // SAFETY: forwarded from the caller.
    unsafe { pass::<Q8Mmla, Mull>(rows, ysum, xs) }
}

#[cfg(test)]
#[path = "i8mm_tests.rs"]
mod tests;
