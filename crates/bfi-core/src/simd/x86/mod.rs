//! AVX2 + FMA (+ F16C) kernels (x86_64). [`KERNELS`] is installed only after
//! [`available`] confirmed all three features at runtime; every entry point relies on it.
//!
//! - [`float`]: the f32 dot and `axpy`.
//! - [`q8`]: `Q8_0`, `Q1_0`, `PQ2_0`, `PTQ1_0` weights over `Q8_0` activations (tiles).
//! - [`kquant`]: `Q4_K`, `Q5_K`, `Q6_K` weights over `Q8_K` activations (tiles).
//! - [`group`]: the 8-row × T-token group kernels over `simd::repack`ed rows.
//!
//! Block scales convert with F16C (f16 → f32 is exact, so this equals the scalar
//! conversion).

use core::arch::x86_64::*;

use bfi_gguf::{TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};

use super::act::{BlockQ8K, BlockQ8_0};
use super::repack::*;
use super::{Kernels, SimdLevel};

mod float;
mod group;
mod kquant;
mod q8;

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

pub(super) static KERNELS: Kernels = Kernels {
    level: SimdLevel::Avx2Fma,
    dot_f32,
    axpy,
    rows: &[],
    tiles: &[
        quant_entry!(TYPE_Q8_0, Q8_0, tile_q8_0, TILE_TOKENS, repack_q8_0, group_q8, GROUP_BLOCK_BYTES, Q8_0_GROUP_MIN_TOKENS, GROUP_TOKENS),
        quant_entry!(TYPE_Q1_0, Q8_0, tile_q1_0, TILE_TOKENS, repack_q1_0, group_q8_small, GROUP_BLOCK_BYTES, LOWBIT_GROUP_MIN_TOKENS, GROUP_TOKENS),
        quant_entry!(TYPE_PQ2_0, Q8_0, tile_pq2_0, TILE_TOKENS, repack_pq2_0, group_q8_small, GROUP_BLOCK_BYTES, LOWBIT_GROUP_MIN_TOKENS, GROUP_TOKENS),
        quant_entry!(TYPE_PTQ1_0, Q8_0, tile_ptq1_0, TILE_TOKENS, repack_ptq1_0, group_q8_small, GROUP_BLOCK_BYTES, LOWBIT_GROUP_MIN_TOKENS, GROUP_TOKENS),
        quant_entry!(TYPE_Q4_K, Q8K, tile_q4_k, TILE_TOKENS, repack_q4_k, group_k_sum4, K_GROUP_BYTES, K_GROUP_MIN_TOKENS, GROUP_TOKENS),
        quant_entry!(TYPE_Q5_K, Q8K, tile_q5_k, TILE_TOKENS, repack_q5_k, group_k_sum4, K_GROUP_BYTES, K_GROUP_MIN_TOKENS, GROUP_TOKENS),
        quant_entry!(TYPE_Q6_K, Q8K, tile_q6_k, TILE_TOKENS, repack_q6_k, group_k, K_GROUP_BYTES, K_GROUP_MIN_TOKENS, GROUP_TOKENS),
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
tile_dispatch!(tile_q8_0, BlockQ8_0, codes_tile, Q8_0);
tile_dispatch!(tile_q1_0, BlockQ8_0, codes_tile, Q1_0);
tile_dispatch!(tile_pq2_0, BlockQ8_0, codes_tile, Pq2_0);
tile_dispatch!(tile_ptq1_0, BlockQ8_0, codes_tile, Ptq1_0);
tile_dispatch!(tile_q4_k, BlockQ8K, q4_k_tile);
tile_dispatch!(tile_q5_k, BlockQ8K, q5_k_tile);
tile_dispatch!(tile_q6_k, BlockQ8K, q6_k_tile);
group_dispatch!(group_q8, BlockQ8_0, q8_group, false);
group_dispatch!(group_q8_small, BlockQ8_0, q8_group, true);
group_dispatch!(group_k, BlockQ8K, k_group, false, true);
group_dispatch!(group_k_sum4, BlockQ8K, k_group, true, false);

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
