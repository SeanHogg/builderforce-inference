//! The softmax and SwiGLU kernels of every `simd::prefill` table this CPU runs, and the
//! dispatchers over the active one, against the scalar loops, bit for bit on every
//! platform: all compute `simd::expf`.

use super::*;
use crate::simd::prefill::runnable;
use bfi_gguf::synthetic_floats;

fn assert_same(got: &[f32], want: &[f32], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "{what} [{i}]: {g} vs scalar {w}");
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
    let mut want = x.clone();
    swiglu_scalar(&mut want, &up);
    let mut got = x.clone();
    swiglu_into(&mut got, &up);
    assert_same(&got, &want, "swiglu");
    for f in runnable().filter_map(|p| p.swiglu) {
        got.copy_from_slice(&x);
        f(&mut got, &up);
        assert_same(&got, &want, "a table's swiglu");
    }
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
                for f in runnable().filter_map(|p| p.softmax) {
                    got.copy_from_slice(&row);
                    f(&mut got);
                    assert_same(&got, &want, &format!("a table's softmax n={n} spread={spread} {special:?}"));
                }
            }
        }
    }
}

#[test]
fn regression_a_batchs_norms_equal_each_rows_ordered_sum_bit_for_bit() {
    // regression: a norm added one row's squares at a time. Several rows now take turns;
    // each must keep its own ordered sum, in full blocks of rows and in what is left.
    for (rows, d) in [(1, 7), (SUM_ROWS, 16), (2 * SUM_ROWS + 3, 33), (200, 128)] {
        let x = synthetic_floats(rows * d, 9);
        let weight = synthetic_floats(d, 10);
        let (xt, wt) = (Tensor::f32(vec![rows, d], x.clone()), Tensor::f32(vec![d], weight.clone()));
        let (rms, l2) = (rms_norm(&xt, &wt, 1e-6).unwrap(), l2_norm(&xt, 1e-6).unwrap());
        for (r, row) in x.chunks(d).enumerate() {
            let mut sum = 0.0f32;
            for v in row {
                sum += v * v;
            }
            let (s, n) = ((sum / d as f32 + 1e-6).sqrt().recip(), (sum + 1e-6).sqrt().recip());
            for i in 0..d {
                assert_eq!(rms.as_f32().unwrap()[r * d + i].to_bits(), (row[i] * s * weight[i]).to_bits(), "rms rows={rows} d={d} [{r}][{i}]");
                assert_eq!(l2.as_f32().unwrap()[r * d + i].to_bits(), (row[i] * n).to_bits(), "l2 rows={rows} d={d} [{r}][{i}]");
            }
        }
    }
}
