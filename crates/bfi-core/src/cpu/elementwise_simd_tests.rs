//! The active level's softmax and SwiGLU kernels (`simd::prefill`) against the scalar
//! loops. The scalar `exp` is the platform's `expf`; the kernels compute glibc's, so on
//! Linux the bits are equal, and elsewhere within an ulp of `exp` per element.

use super::*;
use bfi_gguf::synthetic_floats;

const GLIBC: bool = cfg!(all(target_os = "linux", target_env = "gnu"));

fn assert_same(got: &[f32], want: &[f32], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let same = if GLIBC { g.to_bits() == w.to_bits() } else { (g - w).abs() <= 1e-6 * w.abs().max(1e-30) };
        assert!(same || (g.is_nan() && w.is_nan()), "{what} [{i}]: {g} vs scalar {w}");
    }
}

#[test]
fn regression_swiglu_equals_the_scalar_silu_over_the_whole_range() {
    // regression: SwiGLU called libm's exp once per element. A dense sweep of f32 values
    // (every sign, denormals to past the underflow of exp) plus the special values.
    let mut x: Vec<f32> = (0..=0x42F0_0000u32).step_by(7919).map(f32::from_bits).collect();
    x.extend([0.0, 87.5, 88.8, 103.9, 104.0, 1e10, f32::MAX, f32::MIN_POSITIVE]);
    x.extend(x.clone().iter().map(|v| -v));
    x.push(f32::NAN);
    let up = synthetic_floats(x.len(), 3);
    let (mut got, mut want) = (x.clone(), x);
    swiglu_into(&mut got, &up);
    swiglu_scalar(&mut want, &up);
    assert_same(&got, &want, "swiglu");
}

#[test]
fn regression_softmax_equals_the_scalar_loop_at_every_length() {
    // regression: softmax called libm's exp once per key. Lengths around the vector width,
    // wide spreads (weights that underflow to 0) and non-finite scores.
    for n in (1..=50).chain([128, 511, 512]) {
        for spread in [1.0f32, 30.0, 400.0] {
            let mut row: Vec<f32> = synthetic_floats(n, n as u32 + 1).iter().map(|v| v * spread).collect();
            for special in [None, Some(f32::NEG_INFINITY), Some(f32::NAN), Some(f32::INFINITY)] {
                if let Some(v) = special {
                    row[n / 2] = v;
                }
                let (mut got, mut want) = (row.clone(), row.clone());
                softmax_row(&mut got);
                softmax_row_scalar(&mut want);
                assert_same(&got, &want, &format!("softmax n={n} spread={spread} {special:?}"));
            }
        }
    }
}
