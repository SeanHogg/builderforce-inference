//! The x86 tables against each other and against the shared reference checks.

use super::super::tests::assert_row_kernels_match_reference;
use super::super::tile_tests::assert_tiles_match_reference;
use super::*;
use crate::skip_test;

#[test]
fn avx2_kernels_match_their_scalar_references() {
    if !available() {
        skip_test("AVX2+FMA+F16C not detected; x86 kernel tests skipped");
        return;
    }
    assert_row_kernels_match_reference(&KERNELS);
}

#[test]
fn avx2_tiles_match_the_dequantized_references_at_every_width() {
    if !available() {
        skip_test("AVX2+FMA+F16C not detected; x86 tile tests skipped");
        return;
    }
    assert_tiles_match_reference(&KERNELS);
}

#[test]
fn avx2_kernels_are_exact_on_saturated_blocks() {
    if !available() {
        skip_test("AVX2+FMA+F16C not detected; x86 saturation tests skipped");
        return;
    }
    super::super::saturation_tests::assert_saturated_blocks_are_exact(&KERNELS);
}

#[test]
fn avx2_q1_0_decode_rows_equal_the_scalar_reference_and_the_tile_bit_for_bit() {
    if !available() {
        skip_test("AVX2+FMA+F16C not detected; x86 decode-rows tests skipped");
        return;
    }
    super::super::decode_rows_tests::assert_decode_rows_match_reference(&KERNELS);
}

#[test]
fn avx2_q8_0_decode_rows_equal_the_scalar_reference_and_the_tile_bit_for_bit() {
    if !available() {
        skip_test("AVX2+FMA+F16C not detected; x86 decode-rows tests skipped");
        return;
    }
    super::super::decode_rows_tests::assert_q8_0_decode_rows_match_reference(&KERNELS);
}

#[test]
fn avx2_k_quant_tiles_equal_the_exact_reference_bit_for_bit() {
    if !available() {
        skip_test("AVX2+FMA+F16C not detected; x86 K-quant tile tests skipped");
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
        skip_test("AVX2+FMA+F16C not detected; x86 table tests skipped");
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
        skip_test("AVX-VNNI not detected; its table's checks skipped");
    }
    if vnni::avx512_vnni() {
        assert_vnni_table_matches_reference(&KERNELS_AVX512_VNNI);
    } else {
        skip_test("AVX-512 VNNI/BW/VL not detected; its table's checks skipped");
    }
}

/// So the AVX-VNNI checks cannot pass by skipping themselves where CI emulates such a CPU.
#[test]
#[ignore = "needs a CPU with AVX-VNNI and no AVX-512; cpu-kernels.yml emulates one"]
fn the_avx_vnni_table_is_the_one_this_cpu_runs() {
    assert!(vnni::avx_vnni(), "AVX-VNNI not detected");
    assert!(!is_x86_feature_detected!("avx512f"), "AVX-512 detected: another table runs");
    assert!(core::ptr::eq(best(), &KERNELS_AVX_VNNI));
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
        skip_test("AVX2+FMA+F16C not detected; F16C test skipped");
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
