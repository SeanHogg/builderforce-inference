//! NEON passes of the decode kernel ([`crate::simd::decode_rows`]): eight rows · one
//! `Q8_0` activation row, generic over the byte dot ([`I8Dot`]: `sdot` or `smull`).
//! [`pass`] is the one loop (scales, activation loads, two 4-row FMA vectors); each
//! format supplies only its 8-row integer dot of one 32-weight sub-block ([`RowsDot`]:
//! [`Q1`], [`Q8`]), reduced by the shared pairwise-add tree ([`row_totals`]).
//!
//! - `Q1_0` ([`Q1`]): duplicate the sub-block's 4 bit bytes, spread each byte over 8
//!   lanes (`tbl`), and test each lane's own bit (`cmtst`): a byte mask that is `−1`
//!   where the weight is `+1`. Dotting the mask with the activations gives
//!   `−S = −Σ_set y` with no further decode; `Σ w·y = 2S − Σy`.
//! - `Q8_0` ([`Q8`]): the codes dot the activations directly, through the 1-row tile's
//!   own lane dot (`super::q8::lanes32`), so every row's i32 is the tile's exactly.
//!
//! The block's eight f16 scales are packed in two general registers and widened by
//! `fcvtl` ([`row_scales`]): one instruction per four rows, exact, instead of eight
//! software conversions through a stack array (that matters for `Q8_0`, whose block is
//! one sub-block).

use core::arch::aarch64::*;
use core::marker::PhantomData;

use super::idot::{I8Dot, Mull, Sdot};
use super::q8::{lanes32, ld, Q1_LANE_BIT};
use crate::simd::act::BlockQ8_0;
use crate::simd::decode_rows::{self as dr, Format, Pass, PASS_ROWS};

/// One format's NEON integer dot of one 32-weight sub-block, eight rows at once.
pub(super) trait RowsDot {
    const FORMAT: &'static Format;
    /// Loop-invariant vectors the dot reads (loaded once per pass).
    type Consts: Copy;
    /// SAFETY (caller): baseline NEON (always on aarch64).
    unsafe fn consts() -> Self::Consts;
    /// Rows 0..4 and 4..8: the exact `Σ w·y` of each row's sub-block whose codes start
    /// at byte `off` of the row, with the activations `y` (two 16-byte halves), whose
    /// sum is `ysum` (0 unless `FORMAT.sums`).
    /// SAFETY (caller): the CPU supports `D`; `FORMAT.sub_bytes` readable bytes at
    /// every `ptr[r] + off`.
    unsafe fn dots<D: I8Dot>(
        ptr: &[*const u8; PASS_ROWS],
        off: usize,
        y: (int8x16_t, int8x16_t),
        ysum: i32,
        c: Self::Consts,
    ) -> [int32x4_t; 2];
}

/// The NEON pass of format `R` on byte dot `D`, as a table registers it
/// (`decode_rows::entry`): `Neon<R, Mull>` in the baseline table, `Neon<R, Sdot>` in
/// the `dotprod` one.
pub(super) struct Neon<R, D>(PhantomData<(R, D)>);

impl<R: RowsDot> Pass for Neon<R, Mull> {
    const FORMAT: &'static Format = R::FORMAT;
    /// SAFETY (caller): [`Pass::pass`]'s shape (NEON is baseline on aarch64).
    unsafe fn pass(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
        // SAFETY: forwarded from the caller.
        unsafe { pass::<R, Mull>(rows, ysum, xs) }
    }
}

impl<R: RowsDot> Pass for Neon<R, Sdot> {
    const FORMAT: &'static Format = R::FORMAT;
    /// SAFETY (caller): `dotprod` present (the table is installed only after it was
    /// detected), plus [`Pass::pass`]'s shape.
    unsafe fn pass(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
        // SAFETY: forwarded from the caller.
        unsafe { pass_sdot::<R>(rows, ysum, xs) }
    }
}

/// [`pass`] on `sdot`, compiled with `dotprod` on so the instruction inlines.
/// SAFETY (caller): `dotprod` present, plus [`pass`]'s contract.
#[target_feature(enable = "dotprod")]
unsafe fn pass_sdot<P: RowsDot>(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
    // SAFETY: forwarded from the caller.
    unsafe { pass::<P, Sdot>(rows, ysum, xs) }
}

/// Four f16 (the `u16` lanes of `bits`, lane 0 lowest) widened exactly: `fcvtl`, base
/// AdvSIMD (the f16 vector type is not stable Rust, so the one instruction is asm).
#[inline(always)]
fn f16x4(bits: u64) -> float32x4_t {
    let out: float32x4_t;
    // SAFETY: `fcvtl` only reads its vector operand and writes `out`; NEON is baseline.
    unsafe {
        core::arch::asm!(
            "fcvtl {o:v}.4s, {h:v}.4h",
            o = lateout(vreg) out,
            h = in(vreg) vcreate_s16(bits),
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// The eight rows' f16 scales at byte `off` (rows 0..4, 4..8), widened exactly.
/// SAFETY (caller): 2 readable bytes at every `ptr[r] + off`.
#[inline(always)]
unsafe fn row_scales(ptr: &[*const u8; PASS_ROWS], off: usize) -> [float32x4_t; 2] {
    // SAFETY: the caller guarantees the scale bytes.
    let h = |r: usize| u64::from(unsafe { ptr[r].add(off).cast::<u16>().read_unaligned() });
    let lo = h(0) | (h(1) << 16) | (h(2) << 32) | (h(3) << 48);
    let hi = h(4) | (h(5) << 16) | (h(6) << 32) | (h(7) << 48);
    [f16x4(lo), f16x4(hi)]
}

/// Eight rows' four-lane partial sums reduced to their totals, rows 0..4 and 4..8.
#[inline(always)]
fn row_totals(d: [int32x4_t; PASS_ROWS]) -> [int32x4_t; 2] {
    // SAFETY: baseline NEON.
    unsafe {
        [
            vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3])),
            vpaddq_s32(vpaddq_s32(d[4], d[5]), vpaddq_s32(d[6], d[7])),
        ]
    }
}

/// SAFETY (caller): the CPU supports `D`; each row is `xs.len() / subs` whole blocks of
/// `P::FORMAT`; `ysum.len() == xs.len()` when the format has sums.
#[inline(always)]
unsafe fn pass<P: RowsDot, D: I8Dot>(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
    let f = P::FORMAT;
    let nb = xs.len() / f.subs;
    debug_assert!(
        (!f.sums || ysum.len() == xs.len()) && rows.iter().all(|r| r.len() == nb * f.block_bytes)
    );
    let ptr: [*const u8; PASS_ROWS] = core::array::from_fn(|r| rows[r].as_ptr());
    // SAFETY: every access is in bounds by the caller's contract (block `b` of every
    // row, activation block `i < xs.len()`, its sum `i < ysum.len()` with sums).
    unsafe {
        let c = P::consts();
        let mut acc = [vdupq_n_f32(0.0); 2];
        for b in 0..nb {
            let dw = row_scales(&ptr, b * f.block_bytes);
            for s in 0..f.subs {
                let i = f.subs * b + s;
                let y = xs.get_unchecked(i);
                let ya = (ld(y.qs.as_ptr()), ld(y.qs.as_ptr().add(16)));
                let ys = if f.sums { *ysum.get_unchecked(i) } else { 0 };
                let v = P::dots::<D>(&ptr, f.codes_at(b, s), ya, ys, c);
                for (acc, (dw, v)) in acc.iter_mut().zip(dw.iter().zip(v)) {
                    *acc = vfmaq_f32(*acc, vmulq_n_f32(*dw, y.d), vcvtq_f32_s32(v));
                }
            }
        }
        let mut out = [0.0f32; PASS_ROWS];
        vst1q_f32(out.as_mut_ptr(), acc[0]);
        vst1q_f32(out.as_mut_ptr().add(4), acc[1]);
        out
    }
}

/// `Q1_0`'s lookup tables: the `tbl` spreads of a sub-block's two halves and the
/// `cmtst` lane bits.
#[derive(Clone, Copy)]
pub(super) struct Tables {
    spread: (uint8x16_t, uint8x16_t),
    bit: uint8x16_t,
}

/// `Q1_0`: `Σ w·y = 2·Σ_set y − Σy`.
pub(super) struct Q1;

impl RowsDot for Q1 {
    const FORMAT: &'static Format = &dr::Q1_0;
    type Consts = Tables;

    #[inline(always)]
    unsafe fn consts() -> Tables {
        // Lanes 0..16 of a sub-block take bit bytes 0, 1; lanes 16..32 take bytes 2, 3.
        const SPREAD: [[u8; 16]; 2] = [
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3],
        ];
        // SAFETY: the tables are 16 bytes each.
        unsafe {
            Tables {
                spread: (vld1q_u8(SPREAD[0].as_ptr()), vld1q_u8(SPREAD[1].as_ptr())),
                bit: vld1q_u8(Q1_LANE_BIT.as_ptr()),
            }
        }
    }

    #[inline(always)]
    unsafe fn dots<D: I8Dot>(
        ptr: &[*const u8; PASS_ROWS],
        off: usize,
        y: (int8x16_t, int8x16_t),
        ysum: i32,
        t: Tables,
    ) -> [int32x4_t; 2] {
        // SAFETY: the caller guarantees `D` and each row's 4 bit bytes at `off`.
        unsafe {
            // Row r's `−S` in lanes. A macro, not a closure: `sdot` must inline with
            // `dotprod` on.
            macro_rules! n {
                ($r:expr) => {{
                    let b = vreinterpretq_u8_u32(vdupq_n_u32(ptr[$r].add(off).cast::<u32>().read_unaligned()));
                    let m0 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(b, t.spread.0), t.bit));
                    let m1 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(b, t.spread.1), t.bit));
                    lanes32::<D>(m0, m1, y)
                }};
            }
            let neg = row_totals([n!(0), n!(1), n!(2), n!(3), n!(4), n!(5), n!(6), n!(7)]);
            // 2S − Σy = −Σy − 2·(−S).
            let neg_ysum = vdupq_n_s32(-ysum);
            [vmlsq_n_s32(neg_ysum, neg[0], 2), vmlsq_n_s32(neg_ysum, neg[1], 2)]
        }
    }
}

/// `Q8_0`: the codes dot the activations directly (no `Σy`).
pub(super) struct Q8;

impl RowsDot for Q8 {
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
        // SAFETY: the caller guarantees `D` and each row's 32 codes at `off`.
        unsafe {
            macro_rules! d {
                ($r:expr) => {{
                    let w = ptr[$r].add(off).cast::<i8>();
                    lanes32::<D>(ld(w), ld(w.add(16)), y)
                }};
            }
            row_totals([d!(0), d!(1), d!(2), d!(3), d!(4), d!(5), d!(6), d!(7)])
        }
    }
}
