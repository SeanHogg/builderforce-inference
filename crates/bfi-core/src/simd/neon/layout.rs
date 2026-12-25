//! One-token kernels over interleaved 16-row groups (`crate::simd::layout`), for a CPU with
//! `dotprod` and `i8mm` (Neoverse N2, V1, V2).
//!
//! A step (4 columns of 16 rows) meets one 4-byte activation lane, `sdot` / `usdot` by
//! element, so every vector of weights takes part in one dot and there is no horizontal
//! add. The 4-bit codes keep two rows per byte: `lo = Σ (v & 15)·y` and `all = Σ v·y` give
//! the high rows as `all − lo = 16 · Σ (v >> 4)·y`, a factor taken out once per block, so
//! the only per-vector decode is one `and`.
//!
//! Every lane is its row's exact integer and the folds are `tile::k_fold`'s (`Q8_0`: the
//! tile's one FMA per block) in the same order: the 1-row tile's bits.

use core::arch::aarch64::*;

use super::decode_rows::f16x4;
use super::q8::ld;
use crate::simd::act::{BlockQ8K, BlockQ8_0};
use crate::simd::layout::{
    self as fmt, LayoutDot, LayoutKernel, LAYOUT_ROWS, Q4_K_CODES, Q4_K_MINS, Q4_K_SCALES, Q6_K_CODES, Q6_K_SCALES, Q6_K_STEP2, Q8_0_CODES,
};

/// Vectors of one 32-bit lane per row.
const LANES: usize = LAYOUT_ROWS / 4;

/// SAFETY of the table: `super::layouts` returns it only after it detected `dotprod` and
/// `i8mm`, the features of every kernel here.
pub(super) static LAYOUTS: [LayoutKernel; 3] = [
    // SAFETY (all three): see above.
    LayoutKernel { layout: &fmt::Q4_K, dot: LayoutDot::Q8K(|g, x, out| unsafe { q4_k(g, x, out) }) },
    LayoutKernel { layout: &fmt::Q6_K, dot: LayoutDot::Q8K(|g, x, out| unsafe { q6_k(g, x, out) }) },
    LayoutKernel { layout: &fmt::Q8_0, dot: LayoutDot::Q8_0(|g, x, out| unsafe { q8_0(g, x, out) }) },
];

/// `acc[i] + Σ_{j<4} a[4i + j] · b[4L + j]`, `a` read as `$a`. (Inline asm: the intrinsic is
/// not stable Rust.) SAFETY (caller): the CPU has `$feature`.
macro_rules! lane_dot {
    ($name:ident, $feature:literal, $insn:literal, $a:ty) => {
        #[inline]
        #[target_feature(enable = $feature)]
        unsafe fn $name<const L: i32>(mut acc: int32x4_t, a: $a, b: int8x16_t) -> int32x4_t {
            // SAFETY: the instruction only reads its vector operands and writes `acc`; its
            // feature is enabled for this function.
            unsafe {
                core::arch::asm!(
                    concat!($insn, " {acc:v}.4s, {a:v}.16b, {b:v}.4b[{l}]"),
                    acc = inout(vreg) acc,
                    a = in(vreg) a,
                    b = in(vreg) b,
                    l = const L,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            acc
        }
    };
}
lane_dot!(sdot_lane, "dotprod", "sdot", int8x16_t);
lane_dot!(usdot_lane, "i8mm", "usdot", uint8x16_t);

/// `$step!(k, y, lane)` for the 8 steps of the 32 activations at `$y`.
macro_rules! steps8 {
    ($step:ident, $y:expr) => {{
        let (y0, y1) = (ld($y), ld($y.add(16)));
        $step!(0, y0, 0);
        $step!(1, y0, 1);
        $step!(2, y0, 2);
        $step!(3, y0, 3);
        $step!(4, y1, 0);
        $step!(5, y1, 1);
        $step!(6, y1, 2);
        $step!(7, y1, 3);
    }};
}

/// The four 6-bit vectors `layout` packs in 48 bytes. SAFETY (caller): 48 bytes at `p`.
#[inline(always)]
pub(super) unsafe fn six(p: *const u8) -> [uint8x16_t; 4] {
    // SAFETY: the caller guarantees the 48 bytes; baseline NEON.
    unsafe {
        let m6 = vdupq_n_u8(63);
        let (a, b, c) = (vld1q_u8(p), vld1q_u8(p.add(16)), vld1q_u8(p.add(32)));
        let top = vsriq_n_u8::<6>(vsriq_n_u8::<4>(vshrq_n_u8::<2>(c), b), a);
        [vandq_u8(a, m6), vandq_u8(b, m6), vandq_u8(c, m6), top]
    }
}

/// The 6-bit codes of 16 bytes of a `Q6_K` double step (`simd::layout`): `v0`, `v1` the two
/// steps' nibbles, `top` their high bits. `[rows r step 0, r + 8 step 0, r step 1, r + 8 step 1]`.
#[inline(always)]
pub(super) fn six_bit_codes(v0: uint8x16_t, v1: uint8x16_t, top: uint8x16_t) -> [uint8x16_t; 4] {
    // SAFETY: baseline NEON.
    unsafe {
        let (m4, m6) = (vdupq_n_u8(15), vdupq_n_u8(63));
        // The nibble under two bits of `top` shifted to bits 4..6.
        [
            vandq_u8(vbslq_u8(m4, v0, vshlq_n_u8::<4>(top)), m6),
            vandq_u8(vsriq_n_u8::<4>(vshlq_n_u8::<2>(top), v0), m6),
            vandq_u8(vbslq_u8(m4, v1, top), m6),
            vsriq_n_u8::<4>(vshrq_n_u8::<2>(top), v1),
        ]
    }
}

/// `tbl` indices that widen bytes `4i..4i + 4` to u32 lanes (255 gives 0).
static WIDEN: [[u8; 16]; LANES] = {
    let mut t = [[255u8; 16]; LANES];
    let mut r = 0;
    while r < LAYOUT_ROWS {
        t[r / 4][4 * (r % 4)] = r as u8;
        r += 1;
    }
    t
};

/// Four rows' f16 at `p`, widened exactly. SAFETY (caller): 8 bytes at `p`.
#[inline(always)]
pub(super) unsafe fn scales4(p: *const u8) -> float32x4_t {
    // SAFETY: the caller guarantees the 8 bytes.
    f16x4(u64::from_le_bytes(unsafe { p.cast::<[u8; 8]>().read_unaligned() }))
}

/// Four rows' f64 accumulators.
type Acc = [float64x2_t; 2];

/// `tile::k_fold`'s one step per row: `acc = fma(d · dy, s, acc)` in f64.
#[inline(always)]
fn fold4(acc: &mut Acc, d: float32x4_t, dy: f64, s: int32x4_t) {
    // SAFETY: baseline NEON.
    unsafe {
        acc[0] = vfmaq_f64(acc[0], vmulq_n_f64(vcvt_f64_f32(vget_low_f32(d)), dy), vcvtq_f64_s64(vmovl_s32(vget_low_s32(s))));
        acc[1] = vfmaq_f64(acc[1], vmulq_n_f64(vcvt_high_f64_f32(d), dy), vcvtq_f64_s64(vmovl_high_s32(s)));
    }
}

/// The accumulators rounded once to f32 (`tile::k_round`).
#[inline(always)]
fn round16(acc: &[Acc; LANES], out: &mut [f32; LAYOUT_ROWS]) {
    for (a, o) in acc.iter().zip(out.chunks_exact_mut(4)) {
        // SAFETY: `o` is 4 floats; baseline NEON.
        unsafe { vst1q_f32(o.as_mut_ptr(), vcvt_high_f32_f64(vcvt_f32_f64(a[0]), a[1])) };
    }
}

/// SAFETY (caller): the CPU has `dotprod` and `i8mm`.
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn q4_k(g: &[u8], x: &[BlockQ8K], out: &mut [f32; LAYOUT_ROWS]) {
    fmt::Q4_K.check(g, x);
    // SAFETY (whole body): `check` gives a whole 2304-byte block per activation block, and
    // every offset below is inside it; the caller guarantees the features.
    unsafe {
        let zero = vdupq_n_s32(0);
        let m4 = vdupq_n_u8(15);
        let widen = WIDEN.each_ref().map(|t| vld1q_u8(t.as_ptr()));
        let mut acc = [[vdupq_n_f64(0.0); 2]; LANES];
        for (g, x) in g.chunks_exact(fmt::Q4_K.group_bytes()).zip(x) {
            let g = g.as_ptr();
            let sc = [six(g.add(Q4_K_SCALES)), six(g.add(Q4_K_SCALES + 48))];
            let mut s = [zero; LANES];
            for j in 0..8 {
                let q = g.add(Q4_K_CODES + 256 * j);
                let (mut lo0, mut lo1, mut all0, mut all1) = (zero, zero, zero, zero);
                macro_rules! step {
                    ($k:literal, $y:ident, $l:literal) => {
                        let (v0, v1) = (vld1q_u8(q.add(32 * $k)), vld1q_u8(q.add(32 * $k + 16)));
                        lo0 = sdot_lane::<$l>(lo0, vreinterpretq_s8_u8(vandq_u8(v0, m4)), $y);
                        lo1 = sdot_lane::<$l>(lo1, vreinterpretq_s8_u8(vandq_u8(v1, m4)), $y);
                        all0 = usdot_lane::<$l>(all0, v0, $y);
                        all1 = usdot_lane::<$l>(all1, v1, $y);
                    };
                }
                steps8!(step, x.qs.as_ptr().add(32 * j));
                let a = widen.map(|w| vreinterpretq_s32_u8(vqtbl1q_u8(sc[j / 4][j % 4], w)));
                s[0] = vmlaq_s32(s[0], lo0, a[0]);
                s[1] = vmlaq_s32(s[1], lo1, a[1]);
                s[2] = vmlaq_s32(s[2], vsubq_s32(all0, lo0), a[2]);
                s[3] = vmlaq_s32(s[3], vsubq_s32(all1, lo1), a[3]);
            }
            // 16 times the high rows' sums: at most 256 · 15 · 63 · 127 · 16 < 2^29.
            s[2] = vshrq_n_s32::<4>(s[2]);
            s[3] = vshrq_n_s32::<4>(s[3]);
            // Σ y of each sub-block as `128 · hi + lo`, `lo` in 0..128, both an i8:
            // `sums` = lo[0..8], hi[0..8].
            let y = vpaddq_s16(vld1q_s16(x.bsums.as_ptr()), vld1q_s16(x.bsums.as_ptr().add(8)));
            let sums = vuzp1q_s8(vreinterpretq_s8_s16(vandq_s16(y, vdupq_n_s16(127))), vreinterpretq_s8_s16(vshrq_n_s16::<7>(y)));
            let mn = [six(g.add(Q4_K_MINS)), six(g.add(Q4_K_MINS + 48))];
            let dy = f64::from(x.d);
            for i in 0..LANES {
                let lo = usdot_lane::<1>(usdot_lane::<0>(zero, mn[0][i], sums), mn[1][i], sums);
                let hi = usdot_lane::<3>(usdot_lane::<2>(zero, mn[0][i], sums), mn[1][i], sums);
                fold4(&mut acc[i], scales4(g.add(8 * i)), dy, s[i]);
                fold4(&mut acc[i], vnegq_f32(scales4(g.add(2 * LAYOUT_ROWS + 8 * i))), dy, vaddq_s32(lo, vshlq_n_s32::<7>(hi)));
            }
        }
        round16(&acc, out);
    }
}

/// SAFETY (caller): the CPU has `dotprod` and `i8mm`.
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn q6_k(g: &[u8], x: &[BlockQ8K], out: &mut [f32; LAYOUT_ROWS]) {
    fmt::Q6_K.check(g, x);
    // SAFETY (whole body): `check` gives a whole 3360-byte block per activation block, and
    // every offset below is inside it; the caller guarantees the features.
    unsafe {
        let mut acc = [[vdupq_n_f64(0.0); 2]; LANES];
        for (g, x) in g.chunks_exact(fmt::Q6_K.group_bytes()).zip(x) {
            let g = g.as_ptr();
            let mut s = [vdupq_n_s32(0); LANES];
            for j in 0..16 {
                // The code is `u − 32`: each sub-block's sum starts at `−32 · Σ y`, so it is
                // the exact `Σ (u − 32)·y`.
                let mut t = [vdupq_n_s32(-32 * i32::from(x.bsums[j])); LANES];
                let y = ld(x.qs.as_ptr().add(16 * j));
                // Two steps: rows 0..8 in `t[0..2]`, rows 8..16 in `t[2..4]`.
                macro_rules! two {
                    ($c:literal, $even:literal, $odd:literal) => {
                        let q = g.add(Q6_K_CODES + Q6_K_STEP2 * (2 * j + $c));
                        for h in 0..2 {
                            let (v0, v1, top) = (vld1q_u8(q.add(16 * h)), vld1q_u8(q.add(32 + 16 * h)), vld1q_u8(q.add(64 + 16 * h)));
                            let [e0, e1, o0, o1] = six_bit_codes(v0, v1, top);
                            t[h] = sdot_lane::<$odd>(sdot_lane::<$even>(t[h], vreinterpretq_s8_u8(e0), y), vreinterpretq_s8_u8(o0), y);
                            t[2 + h] = sdot_lane::<$odd>(sdot_lane::<$even>(t[2 + h], vreinterpretq_s8_u8(e1), y), vreinterpretq_s8_u8(o1), y);
                        }
                    };
                }
                two!(0, 0, 1);
                two!(1, 2, 3);
                let a = ld(g.add(Q6_K_SCALES + 16 * j).cast());
                let (a0, a1) = (vmovl_s8(vget_low_s8(a)), vmovl_high_s8(a));
                s[0] = vmlaq_s32(s[0], t[0], vmovl_s16(vget_low_s16(a0)));
                s[1] = vmlaq_s32(s[1], t[1], vmovl_high_s16(a0));
                s[2] = vmlaq_s32(s[2], t[2], vmovl_s16(vget_low_s16(a1)));
                s[3] = vmlaq_s32(s[3], t[3], vmovl_high_s16(a1));
            }
            for i in 0..LANES {
                fold4(&mut acc[i], scales4(g.add(8 * i)), f64::from(x.d), s[i]);
            }
        }
        round16(&acc, out);
    }
}

/// SAFETY (caller): the CPU has `dotprod`.
#[target_feature(enable = "dotprod")]
unsafe fn q8_0(g: &[u8], x: &[BlockQ8_0], out: &mut [f32; LAYOUT_ROWS]) {
    fmt::Q8_0.check(g, x);
    // SAFETY (whole body): `check` gives a whole 544-byte block per activation block, and
    // every offset below is inside it; the caller guarantees `dotprod`.
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); LANES];
        for (g, x) in g.chunks_exact(fmt::Q8_0.group_bytes()).zip(x) {
            let g = g.as_ptr();
            let q = g.add(Q8_0_CODES).cast::<i8>();
            let mut s = [vdupq_n_s32(0); LANES];
            macro_rules! step {
                ($k:literal, $y:ident, $l:literal) => {
                    s[0] = sdot_lane::<$l>(s[0], ld(q.add(64 * $k)), $y);
                    s[1] = sdot_lane::<$l>(s[1], ld(q.add(64 * $k + 16)), $y);
                    s[2] = sdot_lane::<$l>(s[2], ld(q.add(64 * $k + 32)), $y);
                    s[3] = sdot_lane::<$l>(s[3], ld(q.add(64 * $k + 48)), $y);
                };
            }
            steps8!(step, x.qs.as_ptr());
            for i in 0..LANES {
                acc[i] = vfmaq_f32(acc[i], vmulq_n_f32(scales4(g.add(8 * i)), x.d), vcvtq_f32_s32(s[i]));
            }
        }
        for (a, o) in acc.iter().zip(out.chunks_exact_mut(4)) {
            vst1q_f32(o.as_mut_ptr(), *a);
        }
    }
}
