//! The active level's softmax and SwiGLU kernels (`simd::prefill`) against the scalar
//! loops, bit for bit on every platform: both compute `simd::expf`.

use super::*;
use crate::simd::prefill::{Lanes, PANEL_ROWS};
use crate::skip_test;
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
    let (mut got, mut want) = (x.clone(), x);
    swiglu_into(&mut got, &up);
    swiglu_scalar(&mut want, &up);
    assert_same(&got, &want, "swiglu");
}

#[test]
fn regression_the_scalar_loops_take_the_shared_exp_not_the_platforms() {
    // regression: the scalar loops called `f32::exp` while the AVX-512 kernels computed
    // glibc's, so off glibc a prefill and a decode differed in the last place. The two tests
    // beside this one see that only on a CPU with vector kernels; this one needs none: it
    // fails wherever the platform's `expf` is another one (Windows, macOS, musl).
    use crate::simd::expf::exp;
    for x in (0..=0x42F0_0000u32).step_by(7919).map(f32::from_bits) {
        let down = exp(-x);
        let (mut row, sum) = ([x, 0.0], 1.0 + down);
        softmax_row_scalar(&mut row);
        assert_same(&row, &[1.0 / sum, down / sum], "softmax");
        let (mut gate, high) = ([x, -x], 1.0 / (1.0 + down));
        swiglu_scalar(&mut gate, &[1.0, 1.0]);
        assert_same(&gate, &[x * high, -x * (down / (1.0 + down))], "swiglu");
        if x <= 20.0 {
            assert_same(&[softplus_f(x), softplus_f(-x)], &[exp(x).ln_1p(), down.ln_1p()], "softplus");
        } else {
            assert_same(&[softplus_f(x), softplus_f(-x)], &[x, down], "softplus");
        }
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

#[test]
fn a_panels_softmax_equals_the_scalar_one_per_row() {
    let Some(p) = prefill::active().panels.as_ref() else { return skip_test("no attention panels at this level") };
    let inf = f32::INFINITY;
    for n_keys in [0, 1, 2, 5, 16, 130, 513] {
        // Lanes 0..8 spread from weights that all count to ones that underflow; then rows with
        // masked ends, a NaN, a +inf, no finite score at all, and one finite score.
        let x = synthetic_floats(n_keys * PANEL_ROWS, 9);
        let score = |s: usize, r: usize| {
            let v = x[s * PANEL_ROWS + r];
            match r {
                0..8 => v * 4.0f32.powi(r as i32),
                8 if s < n_keys / 3 => -inf,
                9 if s > n_keys / 2 => -inf,
                10 if s % 7 == 3 => f32::NAN,
                11 if s % 5 == 1 => inf,
                12 => -inf,
                13 => f32::NAN,
                14 if s != n_keys / 2 => -inf,
                _ => v,
            }
        };
        let mut got: Vec<Lanes> = (0..n_keys).map(|s| Lanes(core::array::from_fn(|r| score(s, r)))).collect();
        (p.softmax)(&mut got);
        for r in 0..PANEL_ROWS {
            let mut want: Vec<f32> = (0..n_keys).map(|s| score(s, r)).collect();
            softmax_row_scalar(&mut want);
            assert_eq!(got.iter().map(|s| s.0[r].to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{n_keys} keys, row {r}");
        }
    }
}
