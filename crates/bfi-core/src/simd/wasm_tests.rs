//! The SIMD-vs-scalar proof, run where the SIMD path exists: `wasm-pack test --node
//! crates/bfi-core` (wasm32 + simd128 from `.cargo/config.toml`).

use super::*;
use bfi_gguf::{
    dequant_tensor, lookup_type, quantize_row_q1_0, synthetic_blocks, synthetic_floats as floats,
};
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test]
fn simd_f32_dot_is_bit_identical_to_its_lane_twin() {
    for n in [0, 1, 3, 4, 5, 8, 127, 128, 1031, 4096] {
        let (a, b) = (floats(n, 11), floats(n, 12));
        assert_eq!(
            dot_f32(&a, &b).to_bits(),
            lanes::dot_f32(&a, &b).to_bits(),
            "n={n}"
        );
        let r = scalar_dot_f32(&a, &b);
        assert!(
            (r - dot_f32(&a, &b)).abs() <= 1e-5 * r.abs().max(1.0),
            "n={n}"
        );
    }
}

#[wasm_bindgen_test]
fn simd_q1_0_row_is_bit_identical_to_its_lane_twin() {
    for blocks in [1, 2, 16, 32, 64] {
        let w = floats(blocks * 128, 13);
        let mut row = vec![0u8; blocks * Q1_0_BLOCK_BYTES];
        for (b, blk) in row.chunks_exact_mut(Q1_0_BLOCK_BYTES).enumerate() {
            quantize_row_q1_0(&w[b * 128..(b + 1) * 128], blk);
        }
        let x = floats(blocks * 128, 14);
        assert_eq!(
            dot_q1_0_row(&row, &x).to_bits(),
            lanes::dot_q1_0_row(&row, &x).to_bits(),
            "blocks={blocks}"
        );
        let r = scalar_dot_q1_0_row(&row, &x);
        assert!(
            (r - dot_q1_0_row(&row, &x)).abs() <= 1e-5 * r.abs().max(1.0),
            "blocks={blocks}"
        );
    }
}

#[wasm_bindgen_test]
fn simd_axpy_is_bit_identical_to_scalar() {
    let x = floats(1029, 15);
    let mut a = floats(1029, 16);
    let mut b = a.clone();
    axpy(&mut a, -0.7, &x);
    scalar_axpy(&mut b, -0.7, &x);
    assert_eq!(a, b);
}

#[wasm_bindgen_test]
fn regression_wasm_k_quant_rows_keep_the_pre_fused_bits() {
    // regression: the browser engine's K-quant rows were "dequantize the row, then one
    // SIMD128 dot_f32"; the fused native vec_dots must not change wasm numerics.
    for id in [
        bfi_gguf::TYPE_Q4_K,
        bfi_gguf::TYPE_Q5_K,
        bfi_gguf::TYPE_Q6_K,
    ] {
        let ty = lookup_type(id).unwrap();
        for blocks in [1usize, 4, 16] {
            let row = synthetic_blocks(id, blocks, 17).unwrap();
            let x = floats(blocks * ty.block_elems, 18);
            let mut w = vec![0.0f32; blocks * ty.block_elems];
            dequant_tensor(ty, &row, &mut w).unwrap();
            let old = dot_f32(&w, &x);
            let got = row_dot(id).expect("wasm K-quant row kernel")(&row, &x);
            assert_eq!(got.to_bits(), old.to_bits(), "{} blocks={blocks}", ty.name);
        }
    }
}
