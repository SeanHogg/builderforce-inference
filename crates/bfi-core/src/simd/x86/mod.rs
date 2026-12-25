//! AVX2 + FMA (+ F16C) kernels (x86_64). [`KERNELS`] is installed only after
//! [`available`] confirmed all three features at runtime; every entry point relies on it.
//! [`best`] picks, on top of that, a table whose decode passes and prefill group kernels
//! run on VNNI ([`KERNELS_AVX512_VNNI`], [`KERNELS_AVX_VNNI`]); the three tables share
//! the 1-row tiles and widths ([`x86_tiles!`]).
//!
//! - [`float`]: the f32 dot and `axpy`.
//! - [`q8`]: `Q8_0`, `Q1_0`, `PQ2_0`, `PTQ1_0` tiles; [`kquant`]: `Q4_K`, `Q5_K`, `Q6_K` tiles.
//! - [`group`]: the 8-row × T-token group kernels over `simd::repack`ed rows.
//! - [`decode_rows`]: the one-token `Q1_0` and `Q8_0` passes, eight rows at a time
//!   (`simd::decode_rows`). `Q4_K`, `Q5_K` and `Q6_K` decode on their 1-row tiles.
//! - [`vnni`]: the decode passes' VNNI integer dots; [`vnni_group`]: the VNNI prefill group
//!   kernels.
//! - [`PREFILL_AVX512`] (`simd::prefill`, AVX-512 VNNI CPUs): [`attn512`] attention over
//!   several query rows, [`exp512`] softmax / SwiGLU / activation quantizer, [`vnni_wide`]
//!   16-row groups. [`layout512`]: one-token kernels over interleaved weights.
//!
//! Block scales convert with F16C (f16 → f32 is exact: the scalar conversion's value).

use core::arch::x86_64::*;

use super::act::{BlockQ8K, BlockQ8_0};
use super::attn_rows;
use super::decode_rows::entry as rows_entry;
use super::decode_step::{DECODE_STEPS, DECODE_STEPS_STREAM};
use super::prefill::{AttnRows, Prefill, NONE};
use super::{Kernels, QuantDot, SimdLevel};
use bfi_gguf::TYPE_Q8_0;

mod attn512;
mod decode_rows;
mod exp512;
mod expand512;
mod float;
mod group;
mod k_row;
mod kquant;
pub(super) mod layout512;
mod q8;
mod q8_seq;
mod repack512;
mod vnni;
mod vnni_group;
mod vnni_wide;

use decode_rows::{Avx2, Q1 as RowsQ1, Q8 as RowsQ8};
use group::{k_group, q8_group};
use kquant::{q4_k_tile, q5_k_tile, q6_k_tile};
use q8::{codes_tile, Pq2_0, Ptq1_0, Q1_0, Q8_0};
use vnni::{Avx512Vnni, AvxVnni, Evex, Q1Mask, Q8Vnni, Vex};
use vnni_group::{k_group_avx512_vnni, k_group_avx_vnni, q8_group_avx512_vnni, q8_group_avx_vnni};

/// AVX2, FMA and F16C all present on this CPU.
pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

/// The fastest table this CPU runs: AVX-512 VNNI, else AVX-VNNI, else AVX2. Called only
/// after [`available`] held (each VNNI check includes it anyway).
pub(super) fn best() -> &'static Kernels {
    if vnni::avx512_vnni() {
        &KERNELS_AVX512_VNNI
    } else if vnni::avx_vnni() {
        &KERNELS_AVX_VNNI
    } else {
        &KERNELS
    }
}

/// The tables this CPU can run.
#[cfg(test)]
pub(super) fn detected() -> Vec<&'static Kernels> {
    let tables = [(available(), &KERNELS), (vnni::avx_vnni(), &KERNELS_AVX_VNNI), (vnni::avx512_vnni(), &KERNELS_AVX512_VNNI)];
    tables.into_iter().filter(|t| t.0).map(|t| t.1).collect()
}

/// The `simd::prefill` table of this CPU: the AVX-512 ones where [`best`] is the AVX-512
/// VNNI table, else none.
pub(super) fn prefill() -> &'static Prefill {
    if vnni::avx512_vnni() { &PREFILL_AVX512 } else { &NONE }
}

// SAFETY (every closure): `prefill()` returns this table only after `vnni::avx512_vnni()`
// detected AVX-512 F/BW/VL/VNNI on top of AVX2 + FMA + F16C.
static PREFILL_AVX512: Prefill = Prefill {
    attn: Some(AttnRows {
        dots: |k, q, out| unsafe { attn_rows::dots::<attn512::Avx512Rows>(k, q, out) },
        add_rows: |outs, w, v, stride| unsafe { attn_rows::add_rows::<attn512::Avx512Rows>(outs, w, v, stride) },
        min_rows: 2,
    }),
    softmax: Some(|row| unsafe { exp512::softmax(row) }),
    swiglu: Some(|gate, up| unsafe { exp512::swiglu(gate, up) }),
    quantize: Some(|x, qs| unsafe { exp512::quantize(x, qs) }),
    wide: &vnni_wide::WIDE,
};

/// Widest token tile of the 1-row tiles and of the group kernels (measured: see
/// `docs/bench/cpu-kernels-phase3-2026-12-23.md`).
const TILE_TOKENS: usize = 8;
const GROUP_TOKENS: usize = 4;
/// Fewest prefill tokens for which repacking a group beats the 1-row tiles, per type in
/// table order (`Q8_0, Q1_0, PQ2_0, PTQ1_0, Q4_K, Q5_K, Q6_K`): the first batch where
/// group+repack measured faster than tile-only (`BFI_GROUP_MIN_TOKENS`, 3072x1024, see
/// docs/bench/cpu-kernels-phase3-2026-12-23.md).
const GROUP_MIN_TOKENS: [usize; 7] = [16, 32, 24, 32, 64, 32, 24];

/// The same for the AVX-512 VNNI table, whose tasks run 16-row groups (`vnni_wide`): the
/// smallest measured batch above 8 tokens (spec-decode verifies stay on the tiles) where
/// they beat the tiles on an EPYC 9V45, CPU kernels run 51751211509, group / tile time at
/// 8, 12, 16, 24 and 32 tokens: `Q8_0` .19 .16 .14 .14 .13, `Q1_0` .15 .13 .12 .12 .11,
/// `PQ2_0` 2.52 1.65 1.28 .90 .70, `PTQ1_0` 2.97 1.86 1.52 1.04 .80, `Q4_K` .48 .39 .36 .37
/// .33, `Q5_K` .48 .40 .36 .34 .30, `Q6_K` .44 .35 .33 .32 .29.
const AVX512_GROUP_MIN_TOKENS: [usize; 7] = [12, 12, 24, 32, 12, 12, 12];

/// An x86 tile table: the AVX2 1-row tiles and widths every x86 table shares, with the
/// table's own group kernels and thresholds (in table order).
macro_rules! x86_tiles {
    ($min_tokens:ident: $($group:ident),* $(,)?) => {
        x86_tiles!($min_tokens, k: [tile_q4_k, tile_q5_k, tile_q6_k]: $($group),*)
    };
    ($min_tokens:ident, k: [$($k:ident),*]: $($group:ident),* $(,)?) => {
        quant_table!(
            tiles: [tile_q8_0, tile_q1_0, tile_pq2_0, tile_ptq1_0, $($k),*],
            groups: [$($group),*],
            widths: (TILE_TOKENS, TILE_TOKENS, GROUP_TOKENS),
            min_tokens: $min_tokens
        )
    };
}

/// The AVX2 tiles and group kernels (AVX2 + FMA + F16C only).
const TILES: &[QuantDot] =
    x86_tiles!(GROUP_MIN_TOKENS: group_q8, group_q8_small, group_q8_small, group_q8_small, group_k_sum4, group_k_sum4, group_k);

/// What the three tables share; each sets its own `decode_rows` (and a VNNI table its
/// own group kernels).
const BASE: Kernels = Kernels {
    level: SimdLevel::Avx2Fma,
    dot_f32,
    axpy,
    rows: &[],
    tiles: TILES,
    decode_rows: &[],
    decode_streams: &[],
    decode_steps: DECODE_STEPS,
};

pub(super) static KERNELS: Kernels = Kernels {
    // SAFETY: this table is installed only after `available()` detected AVX2 + FMA + F16C.
    decode_rows: &[
        unsafe { rows_entry::<Avx2<RowsQ1>>() },
        unsafe { rows_entry::<Avx2<RowsQ8>>() },
    ],
    ..BASE
};

/// AVX-VNNI decode passes: `Q8_0` on VEX `vpdpbusd` (`Q1_0` keeps the AVX2 pass: its bit
/// expansion costs the same either way); the `Q8_0` and K-quant prefill groups on VEX
/// `vpdpbusd` (`super::vnni_group`), group width 4 as on AVX2.
pub(super) static KERNELS_AVX_VNNI: Kernels = Kernels {
    // The VNNI group kernels (the `SMALL` AVX2 q8 group keeps Q1_0 / PQ2_0 / PTQ1_0).
    // SAFETY (the VNNI groups): installed only after `vnni::avx_vnni()`.
    tiles: x86_tiles!(
        GROUP_MIN_TOKENS:
        group_q8_avx_vnni,
        group_q8_small,
        group_q8_small,
        group_q8_small,
        group_k_pair_avx_vnni,
        group_k_pair_avx_vnni,
        group_k_avx_vnni
    ),
    decode_rows: &[
        // SAFETY: this table is installed only after `available()` detected AVX2 + FMA + F16C.
        unsafe { rows_entry::<Avx2<RowsQ1>>() },
        // SAFETY: installed only after `vnni::avx_vnni()` detected AVX-VNNI on
        // top of AVX2 + FMA + F16C.
        unsafe { rows_entry::<AvxVnni<Q8Vnni<Vex>>>() },
    ],
    ..BASE
};

/// AVX-512 VNNI decode passes: `Q1_0` on byte k-masks, `Q8_0` on EVEX `vpdpbusd` (ymm),
/// with the one-row stream ([`q8_seq`]) as another decode step; the `Q8_0` prefill group on
/// zmm, the K-quant groups on EVEX ymm.
pub(super) static KERNELS_AVX512_VNNI: Kernels = Kernels {
    // SAFETY (the VNNI groups): installed only after `vnni::avx512_vnni()`.
    tiles: x86_tiles!(
        AVX512_GROUP_MIN_TOKENS,
        k: [tile_q4_k_avx512_vnni, tile_q5_k_avx512_vnni, tile_q6_k_avx512_vnni]:
        group_q8_avx512_vnni,
        group_q8_small,
        group_q8_small,
        group_q8_small,
        group_k_pair_avx512_vnni,
        group_k_pair_avx512_vnni,
        group_k_avx512_vnni
    ),
    // SAFETY (all): installed only after `vnni::avx512_vnni()` detected AVX-512
    // F/BW/VL/VNNI on top of AVX2 + FMA + F16C.
    decode_rows: &[
        unsafe { rows_entry::<Avx512Vnni<Q1Mask>>() },
        unsafe { rows_entry::<Avx512Vnni<Q8Vnni<Evex>>>() },
    ],
    // SAFETY: as above.
    decode_streams: &[(TYPE_Q8_0, unsafe { q8_seq::entry() })],
    decode_steps: DECODE_STEPS_STREAM,
    ..BASE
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
width_dispatch!(group group_q8_avx_vnni, BlockQ8_0, q8_group_avx_vnni);
width_dispatch!(group group_q8_avx512_vnni, BlockQ8_0, q8_group_avx512_vnni);
width_dispatch!(group group_k_pair_avx_vnni, BlockQ8K, k_group_avx_vnni, true, false);
width_dispatch!(group group_k_pair_avx512_vnni, BlockQ8K, k_group_avx512_vnni, true, false);
width_dispatch!(group group_k_avx_vnni, BlockQ8K, k_group_avx_vnni, false, true);
width_dispatch!(group group_k_avx512_vnni, BlockQ8K, k_group_avx512_vnni, false, true);

/// The K-quant tiles of the AVX-512 VNNI table: one token on the zmm row kernel, more on
/// the AVX2 tile (the same bits).
macro_rules! k_tile_avx512_vnni {
    ($name:ident, $row:path, $tile:ident) => {
        fn $name(row: &[u8], xs: &[BlockQ8K], stride: usize, out: &mut [f32]) {
            if out.len() == 1 {
                // SAFETY: only `KERNELS_AVX512_VNNI` holds this tile, and it is installed
                // only after `vnni::avx512_vnni()`.
                unsafe { $row(row, xs, out) }
            } else {
                $tile(row, xs, stride, out)
            }
        }
    };
}
k_tile_avx512_vnni!(tile_q4_k_avx512_vnni, k_row::q4_k_row, tile_q4_k);
k_tile_avx512_vnni!(tile_q5_k_avx512_vnni, k_row::q5_k_row, tile_q5_k);
k_tile_avx512_vnni!(tile_q6_k_avx512_vnni, k_row::q6_k_row, tile_q6_k);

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
    fn avx2_k_quant_tiles_equal_the_exact_reference_bit_for_bit() {
        if !available() {
            skip_note("AVX2+FMA+F16C not detected; x86 K-quant tile tests skipped");
            return;
        }
        super::super::k_tile_tests::assert_k_tiles_match_reference(&KERNELS);
    }

    /// The shared checks a VNNI table passes: everything but the shared `Q8_0` decode-rows
    /// check, whose tile comparison holds only where the AVX2 sign trick is exact — the
    /// VNNI `Q8_0` pass gives the true dot on a `−128` activation, which the quantizer
    /// never produces (`vnni_tests` covers it against the AVX2 pass and tile instead).
    fn assert_vnni_table_matches_reference(k: &Kernels) {
        use super::super::decode_rows_tests::assert_decode_rows_match_reference;
        assert_row_kernels_match_reference(k);
        assert_tiles_match_reference(k);
        super::super::saturation_tests::assert_saturated_blocks_are_exact(k);
        assert_decode_rows_match_reference(k);
        super::super::k_tile_tests::assert_k_tiles_match_reference(k);
    }

    #[test]
    fn the_best_x86_table_passes_the_shared_checks() {
        if !available() {
            skip_note("AVX2+FMA+F16C not detected; x86 table tests skipped");
            return;
        }
        let k = best();
        assert_vnni_table_matches_reference(k);
        if core::ptr::eq(k, &KERNELS) {
            super::super::decode_rows_tests::assert_q8_0_decode_rows_match_reference(k);
        }
    }

    #[test]
    fn the_vnni_tables_pass_the_shared_checks_where_detected() {
        if vnni::avx_vnni() {
            assert_vnni_table_matches_reference(&KERNELS_AVX_VNNI);
        } else {
            skip_note("AVX-VNNI not detected; its table's checks skipped");
        }
        if vnni::avx512_vnni() {
            assert_vnni_table_matches_reference(&KERNELS_AVX512_VNNI);
        } else {
            skip_note("AVX-512 VNNI/BW/VL not detected; its table's checks skipped");
        }
    }

    #[test]
    fn the_vnni_tables_keep_the_avx2_tile_types_and_decode_formats() {
        for (name, k) in [("avxvnni", &KERNELS_AVX_VNNI), ("avx512vnni", &KERNELS_AVX512_VNNI)] {
            let types = |t: &Kernels| t.tiles.iter().map(|q| (q.type_id, q.max_tokens)).collect::<Vec<_>>();
            assert_eq!(types(k), types(&KERNELS), "{name}: the AVX2 tiles");
            assert_eq!(k.level, KERNELS.level, "{name}");
            let formats = |t: &Kernels| t.decode_rows.iter().map(|d| d.format.type_id).collect::<Vec<_>>();
            assert_eq!(formats(k), formats(&KERNELS), "{name}: every AVX2 decode format, in order");
        }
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
