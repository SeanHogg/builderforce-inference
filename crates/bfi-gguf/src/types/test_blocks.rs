//! Test-only: the fused-dot-vs-dequant check every K-quant `vec_dot` is held to.

use super::synthetic::{synthetic_blocks, synthetic_floats};

/// For 16 random blocks of `type_id`: `fused(block, y)` equals `dequant(block) · y`
/// within 1e-5, relative to the dot's magnitude `Σ|w·y|` (the bound float rounding of
/// either summation order respects).
pub fn assert_fused_matches_dequant(
    type_id: u32,
    elems: usize,
    dequant: fn(&[u8], &mut [f32]),
    fused: fn(&[u8], &[f32]) -> f32,
) {
    for seed in 1..=16 {
        let block = synthetic_blocks(type_id, 1, seed).expect("block type");
        let y = synthetic_floats(elems, seed + 100);
        let mut w = vec![0.0f32; elems];
        dequant(&block, &mut w);
        let want: f32 = w.iter().zip(&y).map(|(a, b)| a * b).sum();
        let scale: f32 = w
            .iter()
            .zip(&y)
            .map(|(a, b)| (a * b).abs())
            .sum::<f32>()
            .max(1.0);
        let got = fused(&block, &y);
        assert!(
            (want - got).abs() <= 1e-5 * scale,
            "seed {seed}: dequant·y {want} vs fused {got} (scale {scale})"
        );
    }
}
