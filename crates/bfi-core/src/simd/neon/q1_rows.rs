//! NEON pass of the `Q1_0` decode kernel ([`crate::simd::q1_rows`]): eight rows · one
//! `Q8_0` activation row, generic over the byte dot ([`I8Dot`]: `sdot` or `smull`).
//!
//! Per row and 32-weight sub-block: duplicate the sub-block's 4 bit bytes, spread each
//! byte over 8 lanes (`tbl`), and test each lane's own bit (`cmtst`): a byte mask that
//! is `−1` where the weight is `+1`. Dotting the mask with the activations gives
//! `−S = −Σ_set y` with no further decode. The eight rows' lane sums reduce in one
//! pairwise-add tree to two vectors (rows 0..4, 4..8), `Σ w·y = 2S − Σy`, and one `fma`
//! per vector updates four row accumulators.

use core::arch::aarch64::*;

use super::f16_at;
use super::idot::{I8Dot, Mull, Sdot};
use super::q8::{ld, Q1_LANE_BIT};
use crate::simd::act::BlockQ8_0;
use crate::simd::q1_rows::{drive, PASS_ROWS, SUBS};
use crate::simd::Q1_0_BLOCK_BYTES;

/// The baseline table's `Q1_0` decode entry ([`crate::simd::q1_rows::RowsFn`]).
pub(super) fn rows_q1_0_mull(rows: &[u8], xs: &[BlockQ8_0], ysum: &[i32], out: &mut [f32]) {
    // SAFETY: NEON is baseline on aarch64; `drive` hands `pass` rows of
    // `xs.len() / SUBS` whole blocks and one sum per activation block.
    drive(rows, xs, ysum, out, &|r, ysum, xs| unsafe { pass::<Mull>(r, ysum, xs) })
}

/// The `dotprod` table's `Q1_0` decode entry.
pub(super) fn rows_q1_0_sdot(rows: &[u8], xs: &[BlockQ8_0], ysum: &[i32], out: &mut [f32]) {
    // SAFETY: as above; this table is installed only after `dotprod` was detected.
    drive(rows, xs, ysum, out, &|r, ysum, xs| unsafe { pass_sdot(r, ysum, xs) })
}

/// The pass's lookup tables: the `tbl` spreads of a sub-block's two halves and the
/// `cmtst` lane bits.
#[derive(Clone, Copy)]
struct Tables {
    spread: (uint8x16_t, uint8x16_t),
    bit: uint8x16_t,
}

/// [`pass`] on `sdot`, compiled with `dotprod` on so the instruction inlines.
/// SAFETY (caller): `dotprod` present, plus [`pass`]'s contract.
#[target_feature(enable = "dotprod")]
unsafe fn pass_sdot(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
    // SAFETY: forwarded from the caller.
    unsafe { pass::<Sdot>(rows, ysum, xs) }
}

/// `acc − Σ_set y` over the 32 weights whose bits are the 4 bytes at `bits`, in lanes.
/// SAFETY (caller): 4 readable bytes at `bits`; the CPU supports `D`.
#[inline(always)]
unsafe fn neg_set<D: I8Dot>(bits: *const u8, y: (int8x16_t, int8x16_t), t: Tables) -> int32x4_t {
    // SAFETY: the caller guarantees 4 bytes at `bits` and `D`.
    unsafe {
        let b = vreinterpretq_u8_u32(vdupq_n_u32(bits.cast::<u32>().read_unaligned()));
        let m0 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(b, t.spread.0), t.bit));
        let m1 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(b, t.spread.1), t.bit));
        D::dot(D::dot(vdupq_n_s32(0), m0, y.0), m1, y.1)
    }
}

/// SAFETY (caller): the CPU supports `D`; each row is `xs.len() / SUBS` whole blocks;
/// `ysum.len() == xs.len()`.
#[inline(always)]
unsafe fn pass<D: I8Dot>(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
    // Lanes 0..16 of a sub-block take bit bytes 0, 1; lanes 16..32 take bytes 2, 3.
    const SPREAD: [[u8; 16]; 2] = [
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3],
    ];
    let nb = xs.len() / SUBS;
    debug_assert!(ysum.len() == xs.len() && rows.iter().all(|r| r.len() == nb * Q1_0_BLOCK_BYTES));
    let ptr: [*const u8; PASS_ROWS] = core::array::from_fn(|r| rows[r].as_ptr());
    let mut acc = [vdupq_n_f32(0.0); 2];
    // SAFETY: the tables are 16 bytes each; every other access is in bounds by the
    // caller's contract (block `b` of every row, activation block `i < xs.len()`).
    unsafe {
        let t = Tables {
            spread: (vld1q_u8(SPREAD[0].as_ptr()), vld1q_u8(SPREAD[1].as_ptr())),
            bit: vld1q_u8(Q1_LANE_BIT.as_ptr()),
        };
        for b in 0..nb {
            let base = b * Q1_0_BLOCK_BYTES;
            let dw: [f32; PASS_ROWS] = core::array::from_fn(|r| f16_at(rows[r], base));
            let dw = [vld1q_f32(dw.as_ptr()), vld1q_f32(dw.as_ptr().add(4))];
            for s in 0..SUBS {
                let i = SUBS * b + s;
                let y = xs.get_unchecked(i);
                let ya = (ld(y.qs.as_ptr()), ld(y.qs.as_ptr().add(16)));
                let off = base + 2 + 4 * s;
                // A macro, not a closure: `sdot` must inline with `dotprod` on.
                macro_rules! n {
                    ($r:expr) => {
                        neg_set::<D>(ptr[$r].add(off), ya, t)
                    };
                }
                let lo = vpaddq_s32(vpaddq_s32(n!(0), n!(1)), vpaddq_s32(n!(2), n!(3)));
                let hi = vpaddq_s32(vpaddq_s32(n!(4), n!(5)), vpaddq_s32(n!(6), n!(7)));
                // 2S − Σy = −Σy − 2·(−S).
                let neg_ysum = vdupq_n_s32(-*ysum.get_unchecked(i));
                for (acc, (dw, neg)) in acc.iter_mut().zip(dw.iter().zip([lo, hi])) {
                    let v = vcvtq_f32_s32(vmlsq_n_s32(neg_ysum, neg, 2));
                    *acc = vfmaq_f32(*acc, vmulq_n_f32(*dw, y.d), v);
                }
            }
        }
        let mut out = [0.0f32; PASS_ROWS];
        vst1q_f32(out.as_mut_ptr(), acc[0]);
        vst1q_f32(out.as_mut_ptr().add(4), acc[1]);
        out
    }
}
