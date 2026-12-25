//! The YaRN frequencies against the formula of the paper, worked out here in f64.

use super::*;
use crate::{Backend, CpuBackend, Tensor};
// The same tests run in the wasm build (`wasm-pack test --node crates/bfi-core`).
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// A model stretched `factor` times over `original` positions, as `bfi-models` reads it.
pub(crate) fn yarn(head_dim: usize, freq_base: f32, original: usize, factor: f32) -> RopeParams {
    RopeParams {
        n_dims: head_dim,
        n_ctx: original,
        freq_base,
        freq_scale: 1.0 / factor,
        ext_factor: 1.0,
        attn_factor: 1.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        n_rot: head_dim,
        neox: true,
    }
}

fn close(got: f32, want: f64, what: &str) {
    assert!((got as f64 - want).abs() <= 2e-6 * want.abs(), "{what}: {got} != {want}");
}

#[test]
fn regression_yarn_scales_the_slow_pairs_and_keeps_the_fast_ones() {
    // regression: ext_factor, the betas and the original context were ignored.
    //
    // Pair i of 64 (head 128) has the wavelength 2π · base^(i/64), so it turns
    // T(i) = original / (2π · base^(i/64)) times within the original context. Solved for i:
    // i(T) = 64 · ln(original / (2π · T)) / ln(base). YaRN keeps the pairs below
    // floor(i(32)), divides the frequency of those from ceil(i(1)) by the factor, and mixes
    // the two frequencies linearly between. For the published headers:
    //   base 1e6, original  8192: i(32) = 17.17, i(1) = 33.23  (Bonsai 1.7B)
    //   base 5e6, original  8192: i(32) = 15.38, i(1) = 29.76  (Bonsai 4B)
    //   base 1e6, original 16384: i(32) = 20.38, i(1) = 36.44  (Bonsai 8B)
    for (base, original, low, high) in [(1e6, 8192, 17, 34), (5e6, 8192, 15, 30), (1e6, 16384, 20, 37)] {
        let inv = yarn(128, base as f32, original, 4.0).pairs(128).inv_freq();
        assert_eq!(inv.len(), 64);
        for (i, &got) in inv.iter().enumerate() {
            let trained = f64::powf(base, -(i as f64) / 64.0);
            let want = match i {
                _ if i <= low => trained,
                _ if i >= high => trained / 4.0,
                _ => {
                    let slow = (i - low) as f64 / (high - low) as f64;
                    trained * (1.0 - slow) + trained / 4.0 * slow
                }
            };
            close(got, want, &format!("base {base} original {original} pair {i}"));
        }
    }
}

#[test]
fn regression_yarn_stretches_the_rotated_values() {
    // regression: the rotation kept every pair's length. YaRN's is 0.1 · ln(factor) + 1
    // times as long: 0.1 · 1.386294 + 1 for a factor of 4. Position 0 turns nothing, so
    // there the values are only stretched.
    let params = yarn(8, 10_000.0, 64, 4.0);
    close(params.magnitude(), 1.138_629_436, "magnitude");
    let mut x = Tensor::f32(vec![1, 1, 8], (1..=8).map(|v| v as f32).collect());
    CpuBackend.rope(&mut x, &[0], &params).unwrap();
    for (i, &got) in x.as_f32().unwrap().iter().enumerate() {
        close(got, (i + 1) as f64 * 1.138_629_436, "position 0");
    }
}

#[test]
fn regression_the_cpu_rotates_by_the_yarn_frequencies() {
    // regression: CpuBackend::rope ignored them. A pair (1, 0) becomes
    // magnitude · (cos θ, sin θ), θ = position · frequency.
    let (d, pos) = (128, [3i32, 700]);
    let params = yarn(d, 1e6, 8192, 4.0);
    let inv = params.pairs(d).inv_freq();
    let row = |i: usize| if i % d < d / 2 { 1.0 } else { 0.0 };
    let mut x = Tensor::f32(vec![2, 1, d], (0..2 * d).map(row).collect());
    CpuBackend.rope(&mut x, &pos, &params).unwrap();
    for (row, p) in x.as_f32().unwrap().chunks(d).zip(pos) {
        for i in 0..d / 2 {
            let theta = p as f64 * inv[i] as f64;
            let (sin, cos) = theta.sin_cos();
            let m = params.magnitude() as f64;
            assert!((row[i] as f64 - m * cos).abs() < 3e-4, "cos of pair {i} at {p}");
            assert!((row[i + d / 2] as f64 - m * sin).abs() < 3e-4, "sin of pair {i} at {p}");
        }
    }
}

#[test]
fn regression_a_kept_table_tells_yarn_params_apart() {
    // regression: the kept-table key had none of the YaRN parameters, so a table built for
    // one set would have served another at the same positions.
    let base = yarn(32, 10_000.0, 256, 4.0);
    let cases = [
        RopeParams { ext_factor: 0.0, ..base.clone() },
        RopeParams { ext_factor: 0.5, ..base.clone() },
        RopeParams { beta_fast: 8.0, ..base.clone() },
        RopeParams { beta_slow: 4.0, ..base.clone() },
        RopeParams { n_ctx: 1024, ..base.clone() },
    ];
    let rotate = |p: &RopeParams| {
        let mut x = Tensor::f32(vec![1, 1, 32], vec![1.0; 32]);
        CpuBackend.rope(&mut x, &[77], p).unwrap();
        x.as_f32().unwrap().to_vec()
    };
    for other in &cases {
        let (a, b) = (rotate(&base), rotate(other));
        assert_ne!(a, b, "{other:?}");
        assert_eq!((rotate(&base), rotate(other)), (a, b), "{other:?}");
    }
}

#[test]
fn regression_yarn_decode_equals_prefill() {
    // One token at a time gives the bits of all of them at once.
    let (t, h, d) = (40, 4, 64);
    let params = yarn(d, 1e6, 8192, 4.0);
    let xs = bfi_gguf::synthetic_floats(t * h * d, 5);
    let pos: Vec<i32> = (8180..8180 + t as i32).collect();
    let mut whole = Tensor::f32(vec![t, h, d], xs.clone());
    CpuBackend.rope(&mut whole, &pos, &params).unwrap();
    for (i, want) in whole.as_f32().unwrap().chunks(h * d).enumerate() {
        let mut one = Tensor::f32(vec![1, h, d], xs[i * h * d..(i + 1) * h * d].to_vec());
        CpuBackend.rope(&mut one, &pos[i..=i], &params).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(one.as_f32().unwrap()), bits(want), "token {i}");
    }
}

#[test]
fn without_scaling_the_frequencies_are_the_plain_ones() {
    let plain = RopeParams { freq_scale: 1.0, ext_factor: 0.0, ..yarn(128, 1e6, 32_768, 1.0) };
    let inv = plain.pairs(128).inv_freq();
    for (i, got) in inv.iter().enumerate() {
        assert_eq!(got.to_bits(), (1.0 / 1e6f32.powf((2 * i) as f32 / 128.0)).to_bits(), "pair {i}");
    }
    assert_eq!(plain.magnitude().to_bits(), 1.0f32.to_bits());
}
