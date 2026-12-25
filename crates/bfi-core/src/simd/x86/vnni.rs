//! VNNI passes of the decode kernel ([`crate::simd::decode_rows`]): eight rows · one
//! `Q8_0` activation row through the same x86 pass loop as the AVX2 passes
//! (`super::decode_rows::pass`), so only the 8-row integer dot of one 32-weight
//! sub-block differs. `VPDPBUSD` (u8 × s8, four adjacent products summed into each i32
//! lane, no intermediate saturation) replaces the AVX2 `maddubs` + `madd` pair.
//!
//! - [`AvxVnni`]: the VEX ymm form (`avxvnni`: Intel Alder Lake / 12th gen and later,
//!   Sapphire Rapids, AMD Zen 5). `Q8_0` only ([`Q8Vnni`]); its `Q1_0` stays the AVX2
//!   pass (the bit expansion costs the same, and `dpbusd` would only swap `maddubs`).
//! - [`Avx512Vnni`]: the EVEX ymm form (`avx512vnni` + `avx512vl`: AMD Zen 4, Intel Ice
//!   Lake / Cascade Lake and later). ymm, not zmm: Zen 4 splits a zmm op in two, and the
//!   8-row reduction is per 128-bit lane anyway. With AVX-512BW the `Q1_0` pass
//!   ([`Q1Mask`]) selects the set weights' activations with the row's bits as a k-mask
//!   (no byte expansion of the bits at all).
//!
//! # `Q8_0` ([`Q8Vnni`]): the offset form, and why it equals the AVX2 pass
//!
//! The AVX2 pass (and the 1-row tile, the prefill path) computes each i32 lane `j` as
//! `L_j = Σ_{k = 4j..4j+4} |w_k| · sign(y_k, w_k)` via `maddubs` + `madd(·, 1)`. Its pair
//! sums never saturate: `|w|` (as u8) is at most 128 and the s8 operand is in
//! `[−128, 127]`, so a pair is in `[2·128·(−128), 2·128·127] = [−32768, 32512]` ⊂ i16;
//! `madd` then sums two pairs exactly in i32. So `L_j` is the exact integer
//! `Σ |w_k| · sign(y_k, w_k)`, and that equals `Σ w_k · y_k` for every `y_k ≠ −128`
//! (`w > 0`: `w·y`; `w = 0`: `0`; `w < 0`: `|w| · (−y) = w·y`, and `−y` is exact).
//! Only `y_k = −128` with `w_k < 0` differs (`sign` wraps `−(−128)` to `−128`).
//!
//! This pass flips each code's sign bit, `u_k = w_k ⊕ 0x80 = w_k + 128 ∈ [0, 255]` as
//! u8, and starts each row's `dpbusd` at `−128 · Σ y_k` per lane (computed once per
//! activation block, shared by all eight rows):
//! `lane_j = −128·Σ y_k + Σ (w_k + 128)·y_k = Σ w_k · y_k`, exact in i32 for every
//! input (`|Σ (w+128)·y| ≤ 4·255·128`). Hence:
//! - for `y ∈ [−127, 127]` — every activation the quantizer produces
//!   (`act::quantize_into` clamps to ±127) — every lane equals the AVX2 lane, so every
//!   row's i32 total (summed in any order: i32 addition is exact here) is the AVX2
//!   total, the float update below is the same IEEE operations in the same order, and
//!   the result equals the AVX2 pass and the tile bit for bit;
//! - for an activation byte of `−128` (never produced) this pass gives the true dot,
//!   the scalar reference's value, where the AVX2 sign trick wraps.
//!
//! Cost per row and sub-block: one `vpxor` (load folded) and one `vpdpbusd`, against
//! the AVX2 pass's load, two `vpsignb`, `vpmaddubsw` and `vpmaddwd`.
//!
//! # `Q1_0` ([`Q1Mask`]): identical to the AVX2 pass for every input
//!
//! `S = Σ_set y`: the AVX2 pass forms it from `maddubs(0/1, y)` (pairs in `[−256, 254]`)
//! and an i16 `hadd` tree over at most 32 terms (`[−4096, 4064]` ⊂ i16), so exactly;
//! here `dpbusd(0, 1, maskz(bits, y))` sums the same `y_k` exactly in i32. Same `S`,
//! same `2S − Σy`, same float update: equal bit for bit on every input, `−128` included.

use core::arch::x86_64::*;
use core::marker::PhantomData;

use super::decode_rows::{pass, row_lanes, RowsDot};
use super::load32;
use crate::simd::act::BlockQ8_0;
use crate::simd::decode_rows::{self as dr, Format, Pass, PASS_ROWS};

/// AVX-VNNI (VEX `vpdpbusd` on ymm), on top of the AVX2 table's features.
pub(super) fn avx_vnni() -> bool {
    super::available() && is_x86_feature_detected!("avxvnni")
}

/// AVX-512 VNNI with VL and BW (EVEX `vpdpbusd` on ymm, byte k-masks), on top of the
/// AVX2 table's features.
pub(super) fn avx512_vnni() -> bool {
    super::available()
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni")
}

/// One encoding of `vpdpbusd` on ymm: `src + Σ₄ a(u8) · b(s8)` per i32 lane, exact.
pub(super) trait Dpbusd {
    /// SAFETY (caller): the encoding's features are enabled in the calling body.
    unsafe fn dpbusd(src: __m256i, a: __m256i, b: __m256i) -> __m256i;
}

/// The VEX form (`avxvnni`).
pub(super) struct Vex;

impl Dpbusd for Vex {
    #[inline(always)]
    unsafe fn dpbusd(src: __m256i, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: the caller's body has `avxvnni` on.
        unsafe { _mm256_dpbusd_avx_epi32(src, a, b) }
    }
}

/// The EVEX form (`avx512vnni` + `avx512vl`).
pub(super) struct Evex;

impl Dpbusd for Evex {
    #[inline(always)]
    unsafe fn dpbusd(src: __m256i, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: the caller's body has `avx512vnni` + `avx512vl` on.
        unsafe { _mm256_dpbusd_epi32(src, a, b) }
    }
}

/// The eight rows' i32 lane vectors (`$d!(r)` is row `r`'s) reduced to one vector, lane
/// `r` = row `r`'s total: the AVX2 `Q8_0` pass's `hadd` tree, consumed pairwise.
macro_rules! row_totals {
    ($d:ident) => {
        row_lanes(
            _mm256_hadd_epi32(_mm256_hadd_epi32($d!(0), $d!(1)), _mm256_hadd_epi32($d!(2), $d!(3))),
            _mm256_hadd_epi32(_mm256_hadd_epi32($d!(4), $d!(5)), _mm256_hadd_epi32($d!(6), $d!(7))),
        )
    };
}

/// `Q8_0` on `vpdpbusd` (encoding `D`): sign-flipped codes, the `−128·Σy` offset as the
/// accumulator's start (see the module doc).
pub(super) struct Q8Vnni<D>(PhantomData<D>);

impl<D: Dpbusd> RowsDot for Q8Vnni<D> {
    const FORMAT: &'static Format = &dr::Q8_0;
    #[inline(always)]
    unsafe fn dots(ptr: &[*const u8; PASS_ROWS], off: usize, y: __m256i, _ysum: i32) -> __m256i {
        // SAFETY: the caller's body has AVX2 and `D`'s features; each row's 32 codes are
        // at `off`.
        unsafe {
            let flip = _mm256_set1_epi8(i8::MIN);
            let zero = _mm256_setzero_si256();
            // Lane j: −128 · Σ y over its four bytes, once for all eight rows.
            let base = _mm256_sub_epi32(zero, D::dpbusd(zero, flip, y));
            // Row r's lanes `Σ w·y`. A macro, not a closure: the intrinsics must inline
            // into the target-feature body.
            macro_rules! d {
                ($r:expr) => {
                    D::dpbusd(base, _mm256_xor_si256(load32(ptr[$r].add(off)), flip), y)
                };
            }
            row_totals!(d)
        }
    }
}

/// `Q1_0` on AVX-512BW k-masks + EVEX `vpdpbusd`: `S = Σ_set y` per row from the
/// row's 32 bits as a byte mask, then `Σ w·y = 2S − Σy`.
pub(super) struct Q1Mask;

impl RowsDot for Q1Mask {
    const FORMAT: &'static Format = &dr::Q1_0;
    #[inline(always)]
    unsafe fn dots(ptr: &[*const u8; PASS_ROWS], off: usize, y: __m256i, ysum: i32) -> __m256i {
        // SAFETY: the caller's body has AVX2 + AVX-512 F/BW/VL/VNNI; each row's 4 bit
        // bytes are at `off`.
        unsafe {
            let zero = _mm256_setzero_si256();
            let one = _mm256_set1_epi8(1);
            // Bit k of the little-endian word is weight k (LSB first, as `q1_lane_bits`).
            macro_rules! s {
                ($r:expr) => {
                    Evex::dpbusd(zero, one, _mm256_maskz_mov_epi8(ptr[$r].add(off).cast::<u32>().read_unaligned(), y))
                };
            }
            let set = row_totals!(s);
            _mm256_sub_epi32(_mm256_slli_epi32::<1>(set), _mm256_set1_epi32(ysum))
        }
    }
}

/// The AVX-VNNI pass of format `R`, as a table registers it (`decode_rows::entry`).
pub(super) struct AvxVnni<R>(PhantomData<R>);

impl<R: RowsDot> Pass for AvxVnni<R> {
    const FORMAT: &'static Format = R::FORMAT;
    type Act = BlockQ8_0;
    /// SAFETY (caller): [`avx_vnni`] held (the table is installed only after it), plus
    /// [`Pass::pass`]'s shape.
    unsafe fn pass(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
        // SAFETY: forwarded from the caller.
        unsafe { pass_avx_vnni::<R>(rows, ysum, xs) }
    }
}

/// The AVX-512 VNNI pass of format `R`, as a table registers it.
pub(super) struct Avx512Vnni<R>(PhantomData<R>);

impl<R: RowsDot> Pass for Avx512Vnni<R> {
    const FORMAT: &'static Format = R::FORMAT;
    type Act = BlockQ8_0;
    /// SAFETY (caller): [`avx512_vnni`] held (the table is installed only after it),
    /// plus [`Pass::pass`]'s shape.
    unsafe fn pass(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
        // SAFETY: forwarded from the caller.
        unsafe { pass_avx512_vnni::<R>(rows, ysum, xs) }
    }
}

/// The shared x86 pass loop compiled with AVX-VNNI on, so `R::dots` inlines with it.
/// SAFETY (caller): [`avx_vnni`] held, plus the pass's contract.
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn pass_avx_vnni<R: RowsDot>(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
    // SAFETY: forwarded from the caller.
    unsafe { pass::<R>(rows, ysum, xs) }
}

/// The shared x86 pass loop compiled with AVX-512 F/BW/VL/VNNI on.
/// SAFETY (caller): [`avx512_vnni`] held, plus the pass's contract.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn pass_avx512_vnni<R: RowsDot>(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
    // SAFETY: forwarded from the caller.
    unsafe { pass::<R>(rows, ysum, xs) }
}

#[cfg(test)]
#[path = "vnni_tests.rs"]
mod tests;
