//! AVX2 + FMA (+ F16C) kernels (x86_64). [`KERNELS`] is installed only after
//! [`available`] confirmed all three features at runtime; every entry point relies on it.
//!
//! - [`float`]: the f32 dot and `axpy`.
//! - [`q8`]: `Q8_0`, `Q1_0`, `PQ2_0`, `PTQ1_0` weights over `Q8_0` activations (tiles).
//! - [`kquant`]: `Q4_K`, `Q5_K`, `Q6_K` weights over `Q8_K` activations (tiles).
//! - [`group`]: the 8-row × T-token group kernels over `simd::repack`ed rows.
//! - [`decode_rows`]: the one-token `Q1_0` and `Q8_0` passes, eight rows at a time
//!   (`simd::decode_rows`); [`decode_rows_k`]: the same for `Q4_K` and `Q6_K`.
//!
//! Block scales convert with F16C (f16 → f32 is exact, so this equals the scalar
//! conversion).

use core::arch::x86_64::*;

use super::act::{BlockQ8K, BlockQ8_0};
use super::decode_rows::entry as rows_entry;
use super::{Kernels, SimdLevel};

mod decode_rows;
mod decode_rows_k;
mod float;
mod group;
mod kquant;
mod q8;

use decode_rows::{Avx2, Q1 as RowsQ1, Q8 as RowsQ8};
use decode_rows_k::{Avx2K, Q4K as RowsQ4K, Q6K as RowsQ6K};
use group::{k_group, q8_group};
use kquant::{q4_k_tile, q5_k_tile, q6_k_tile};
use q8::{codes_tile, Pq2_0, Ptq1_0, Q1_0, Q8_0};

/// AVX2, FMA and F16C all present on this CPU.
pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

/// Widest token tile of the 1-row tiles and of the group kernels (measured: see
/// `docs/bench/cpu-kernels-phase3-2026-12-23.md`).
const TILE_TOKENS: usize = 8;
const GROUP_TOKENS: usize = 4;
/// Fewest prefill tokens for which repacking a group beats the 1-row tiles, per type in
/// table order (`Q8_0, Q1_0, PQ2_0, PTQ1_0, Q4_K, Q5_K, Q6_K`): the first batch where
/// group+repack measured faster than tile-only (`BFI_GROUP_MIN_TOKENS`, 3072x1024, see
/// docs/bench/cpu-kernels-phase3-2026-12-23.md).
const GROUP_MIN_TOKENS: [usize; 7] = [16, 32, 24, 32, 64, 32, 24];

pub(super) static KERNELS: Kernels = Kernels {
    level: SimdLevel::Avx2Fma,
    dot_f32,
    axpy,
    rows: &[],
    tiles: quant_table!(
        tiles: [tile_q8_0, tile_q1_0, tile_pq2_0, tile_ptq1_0, tile_q4_k, tile_q5_k, tile_q6_k],
        groups: [group_q8, group_q8_small, group_q8_small, group_q8_small, group_k_sum4, group_k_sum4, group_k],
        widths: (TILE_TOKENS, TILE_TOKENS, GROUP_TOKENS),
        min_tokens: GROUP_MIN_TOKENS
    ),
    // SAFETY: this table is installed only after `available()` detected AVX2 + FMA + F16C.
    decode_rows: &[
        unsafe { rows_entry::<Avx2<RowsQ1>>() },
        unsafe { rows_entry::<Avx2<RowsQ8>>() },
        unsafe { rows_entry::<Avx2K<RowsQ4K>>() },
        unsafe { rows_entry::<Avx2K<RowsQ6K>>() },
    ],
};

// Safe entry points for the table. SAFETY (all): the table is only installed, and the
// tests only call these, after `available()` returned true.
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: see above — AVX2 + FMA + F16C are present.
    unsafe { float::dot_f32_avx2(a, b) }
}
fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
    // SAFETY: see above — AVX2 + FMA + F16C are present.
    unsafe { float::axpy_avx2(out, w, x) }
}
width_dispatch!(tile tile_q8_0, BlockQ8_0, codes_tile, Q8_0);
width_dispatch!(tile tile_q1_0, BlockQ8_0, codes_tile, Q1_0);
width_dispatch!(tile tile_pq2_0, BlockQ8_0, codes_tile, Pq2_0);
width_dispatch!(tile tile_ptq1_0, BlockQ8_0, codes_tile, Ptq1_0);
width_dispatch!(tile tile_q4_k, BlockQ8K, q4_k_tile);
width_dispatch!(tile tile_q5_k, BlockQ8K, q5_k_tile);
width_dispatch!(tile tile_q6_k, BlockQ8K, q6_k_tile);
width_dispatch!(group group_q8, BlockQ8_0, q8_group, false);
width_dispatch!(group group_q8_small, BlockQ8_0, q8_group, true);
width_dispatch!(group group_k, BlockQ8K, k_group, false, true);
width_dispatch!(group group_k_sum4, BlockQ8K, k_group, true, false);

/// 32 bytes at `p`. SAFETY (caller): `p..p+32` is in bounds.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load32(p: *const u8) -> __m256i {
    // SAFETY: the caller guarantees 32 readable bytes at `p`.
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

/// The little-endian f16 at `b[off..off + 2]`, widened exactly.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn f16_at(b: &[u8], off: usize) -> f32 {
    let bits = u16::from_le_bytes([b[off], b[off + 1]]);
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

#[cfg(test)]
mod tests {
    use super::super::tests::{assert_row_kernels_match_reference, skip_note};
    use super::super::tile_tests::assert_tiles_match_reference;
    use super::*;

    #[test]
    fn avx2_kernels_match_their_scalar_references() {
        if !available() {
            skip_note("AVX2+FMA+F16C not detected; x86 kernel tests skipped");
            return;
        }
        assert_row_kernels_match_reference(&KERNELS);
    }

    #[test]
    fn avx2_tiles_match_the_dequantized_references_at_every_width() {
        if !available() {
            skip_note("AVX2+FMA+F16C not detected; x86 tile tests skipped");
            return;
        }
        assert_tiles_match_reference(&KERNELS);
    }

    #[test]
    fn avx2_kernels_are_exact_on_saturated_blocks() {
        if !available() {
            skip_note("AVX2+FMA+F16C not detected; x86 saturation tests skipped");
            return;
        }
        super::super::saturation_tests::assert_saturated_blocks_are_exact(&KERNELS);
    }

    #[test]
    fn avx2_q1_0_decode_rows_equal_the_scalar_reference_and_the_tile_bit_for_bit() {
        if !available() {
            skip_note("AVX2+FMA+F16C not detected; x86 decode-rows tests skipped");
            return;
        }
        super::super::decode_rows_tests::assert_decode_rows_match_reference(&KERNELS);
    }

    #[test]
    fn avx2_q8_0_decode_rows_equal_the_scalar_reference_and_the_tile_bit_for_bit() {
        if !available() {
            skip_note("AVX2+FMA+F16C not detected; x86 decode-rows tests skipped");
            return;
        }
        super::super::decode_rows_tests::assert_q8_0_decode_rows_match_reference(&KERNELS);
    }

    #[test]
    fn avx2_k_quant_decode_rows_equal_the_scalar_reference_and_the_tile_bit_for_bit() {
        if !available() {
            skip_note("AVX2+FMA+F16C not detected; x86 decode-rows tests skipped");
            return;
        }
        super::super::decode_rows_tests::k::assert_k_decode_rows_match_reference(&KERNELS);
    }

    #[test]
    fn f16c_scale_conversion_is_exact() {
        if !available() {
            skip_note("AVX2+FMA+F16C not detected; F16C test skipped");
            return;
        }
        for bits in [0u16, 0x3C00, 0xBC00, 0x0001, 0x7BFF, 0x2E66, 0x8000, 0x7C00] {
            let b = bits.to_le_bytes();
            // SAFETY: `available()` confirmed F16C.
            let got = unsafe { f16_at(&b, 0) };
            assert_eq!(
                got.to_bits(),
                bfi_gguf::f16_to_f32(bits).to_bits(),
                "{bits:#06x}"
            );
        }
    }
}
