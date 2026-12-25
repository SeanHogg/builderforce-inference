//! The scalar activations, the row norms and the broadcasting binary op of the CPU
//! backend.

use super::{last_dim, shape_err, tokens};
use crate::par;
use crate::simd::expf::exp;
use crate::simd::prefill;
use crate::tensor::Tensor;

/// `f` applied to every element of `x` on the token pool — the one body behind the
/// backend's elementwise activations (silu, sigmoid, softplus). Generic over `f`, so each
/// activation monomorphizes to the same loop it had inline.
#[inline(always)]
pub(super) fn unary(x: &Tensor, f: impl Fn(f32) -> f32 + Sync + Send) -> anyhow::Result<Tensor> {
    let x_f = x.as_f32()?;
    let out: Vec<f32> = par::map(par::Pool::for_tokens(tokens(x)), x_f, |&v| f(v));
    Ok(Tensor::f32(x.shape.clone(), out))
}

pub(super) fn sigmoid_f(x: f32) -> f32 {
    if x >= 0.0 {
        let z = exp(-x);
        1.0 / (1.0 + z)
    } else {
        let z = exp(x);
        z / (1.0 + z)
    }
}

pub(super) fn silu_f(x: f32) -> f32 {
    x * sigmoid_f(x)
}

/// `gate[i] = silu(gate[i]) · up[i]`: the one SwiGLU loop of the decode, prefill and
/// composed paths, through the level's kernel where it has one.
pub(super) fn swiglu_into(gate: &mut [f32], up: &[f32]) {
    match prefill::active().swiglu {
        Some(f) => f(gate, up),
        None => swiglu_scalar(gate, up),
    }
}

/// The scalar reference of [`swiglu_into`].
pub(super) fn swiglu_scalar(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = silu_f(*g) * u;
    }
}

pub(super) fn softplus_f(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        exp(x)
    } else {
        exp(x).ln_1p()
    }
}

/// `row = softmax(row)`: max, then exp and sum, then divide, in that order. A
/// non-finite score (a masked `-inf`, a NaN) gets weight 0; a row with no finite score
/// is all zeros. `+inf` is non-finite too: it gets weight 0 and, as the row's max,
/// sends every finite score to `exp(-inf) = 0`, so a row holding `+inf` is all zeros
/// (a textbook softmax gives it NaN). A NaN is never the max. For finite rows this is
/// the textbook op sequence, so every caller (the backend's softmax, attention)
/// produces the same bits for the same row.
pub(super) fn softmax_row(row: &mut [f32]) {
    match prefill::active().softmax {
        Some(f) => f(row),
        None => softmax_row_scalar(row),
    }
}

/// The scalar reference of [`softmax_row`].
pub(super) fn softmax_row_scalar(row: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in row.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for score in row.iter_mut() {
        if score.is_finite() {
            *score = exp(*score - max);
            sum += *score;
        } else {
            *score = 0.0;
        }
    }
    if sum > 0.0 {
        for s in row.iter_mut() {
            *s /= sum;
        }
    }
}

/// Fewest elements one [`map_runs`] task covers: a decode step's rows (a hidden row,
/// one token's heads) stay one inline task; a prefill's are split across the pool.
const MIN_ROWS_TASK_ELEMS: usize = 1 << 14;

/// Rows whose squares [`square_sums`] adds up side by side.
const SUM_ROWS: usize = 8;

/// `sums[r] = Σ_i rows[r · d + i]²`, added in order of `i`. An ordered sum waits for each
/// addition, so [`SUM_ROWS`] rows take turns: the same additions per row, one row's wait
/// filled by the others'.
fn square_sums(rows: &[f32], d: usize, sums: &mut [f32]) {
    for (rows, sums) in rows.chunks(SUM_ROWS * d).zip(sums.chunks_mut(SUM_ROWS)) {
        if let Ok(sums) = <&mut [f32; SUM_ROWS]>::try_from(&mut *sums) {
            let each: [&[f32]; SUM_ROWS] = core::array::from_fn(|r| &rows[r * d..(r + 1) * d]);
            let mut acc = [0.0f32; SUM_ROWS];
            for i in 0..d {
                for (a, row) in acc.iter_mut().zip(&each) {
                    *a += row[i] * row[i];
                }
            }
            *sums = acc;
        } else {
            for (s, row) in sums.iter_mut().zip(rows.chunks_exact(d)) {
                *s = row.iter().map(|v| v * v).sum();
            }
        }
    }
}

/// `f(first, x_rows, out_rows)` for every task's run of whole `d`-wide rows of `x` (`first` is
/// the run's first row) into a new `x`-shaped tensor: the one row split over the token pool.
fn map_runs(x: &Tensor, d: usize, f: impl Fn(usize, &[f32], &mut [f32]) + Sync + Send) -> anyhow::Result<Tensor> {
    let x_f = x.as_f32()?;
    let mut out = vec![0.0f32; x_f.len()];
    let rows_per_task = (MIN_ROWS_TASK_ELEMS / d).max(1);
    par::for_each_chunk_indexed(par::Pool::for_tokens(tokens(x)), &mut out, rows_per_task * d, |c, part| {
        let first = c * rows_per_task;
        f(first, &x_f[first * d..][..part.len()], part);
    });
    Ok(Tensor::f32(x.shape.clone(), out))
}

/// `f(r, x_row, out_row)` for every `d`-wide row of `x` into a new `x`-shaped tensor,
/// rows split over the token pool in whole rows. Each row runs the same `f` alone, so
/// the bits never depend on the thread count (they are the former serial loop's).
pub(super) fn map_rows(x: &Tensor, d: usize, f: impl Fn(usize, &[f32], &mut [f32]) + Sync + Send) -> anyhow::Result<Tensor> {
    map_runs(x, d, |first, xs, out| {
        for (j, (dst, xs)) in out.chunks_mut(d).zip(xs.chunks(d)).enumerate() {
            f(first + j, xs, dst);
        }
    })
}

/// [`map_rows`] for a norm: `f(r, Σ x_row², x_row, out_row)`.
fn map_norms(x: &Tensor, d: usize, f: impl Fn(usize, f32, &[f32], &mut [f32]) + Sync + Send) -> anyhow::Result<Tensor> {
    map_runs(x, d, |first, xs, out| {
        for (b, (out, xs)) in out.chunks_mut(SUM_ROWS * d).zip(xs.chunks(SUM_ROWS * d)).enumerate() {
            let mut sums = [0.0f32; SUM_ROWS];
            square_sums(xs, d, &mut sums[..xs.len() / d]);
            for (j, (dst, xs)) in out.chunks_mut(d).zip(xs.chunks(d)).enumerate() {
                f(first + b * SUM_ROWS + j, sums[j], xs, dst);
            }
        }
    })
}

/// `Backend::rms_norm`: each row of the last dim `d` times `(mean(x²) + eps)^-½` and
/// `weight` (one row of `d`, or one per row).
pub(super) fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> anyhow::Result<Tensor> {
    let x_f = x.as_f32()?;
    let w = weight.as_f32()?;
    let d = last_dim(&x.shape)?;
    if w.len() != d && w.len() != x_f.len() {
        return Err(shape_err("rms_norm", format!("weight len {} != last dim {d}", w.len())));
    }
    if d == 0 || x_f.len() % d != 0 {
        return Err(shape_err("rms_norm", "n_elems not divisible by last dim"));
    }
    let w_per_row = w.len() == d;
    map_norms(x, d, |r, sum_sq, xs, dst| {
        let mean_sq = sum_sq / d as f32;
        let scale = (mean_sq + eps).sqrt().recip();
        let ws = if w_per_row { w } else { &w[r * d..(r + 1) * d] };
        for i in 0..d {
            dst[i] = xs[i] * scale * ws[i];
        }
    })
}

/// `Backend::l2_norm`: each row of the last dim times `(Σx² + eps)^-½`.
pub(super) fn l2_norm(x: &Tensor, eps: f32) -> anyhow::Result<Tensor> {
    let x_f = x.as_f32()?;
    let d = last_dim(&x.shape)?;
    if d == 0 {
        return Ok(Tensor::f32(x.shape.clone(), x_f.to_vec()));
    }
    if x_f.len() % d != 0 {
        return Err(shape_err("l2_norm", "n_elems not divisible by last dim"));
    }
    map_norms(x, d, |_, n2, src, dst| {
        let inv = (n2 + eps).sqrt().recip();
        for i in 0..d {
            dst[i] = src[i] * inv;
        }
    })
}

pub(super) fn binary(
    a: &Tensor,
    b: &Tensor,
    op: fn(f32, f32) -> f32,
    name: &'static str,
) -> anyhow::Result<Tensor> {
    let aa = a.as_f32()?;
    let bb = b.as_f32()?;
    if aa.len() == bb.len() {
        let out: Vec<f32> = aa.iter().zip(bb.iter()).map(|(&x, &y)| op(x, y)).collect();
        return Ok(Tensor::f32(a.shape.clone(), out));
    }
    if bb.len() == 1 {
        let s = bb[0];
        let out: Vec<f32> = aa.iter().map(|&x| op(x, s)).collect();
        return Ok(Tensor::f32(a.shape.clone(), out));
    }
    if aa.len() % bb.len() == 0 {
        let out: Vec<f32> = aa
            .iter()
            .enumerate()
            .map(|(i, &x)| op(x, bb[i % bb.len()]))
            .collect();
        return Ok(Tensor::f32(a.shape.clone(), out));
    }
    Err(shape_err(
        name,
        format!("len {} vs {}", aa.len(), bb.len()),
    ))
}

#[cfg(test)]
mod tests {
    use super::{sigmoid_f, silu_f, softmax_row, softplus_f, unary};
    use crate::tensor::Tensor;

    #[test]
    fn regression_unary_matches_the_inline_elementwise_map() {
        let vals = [-25.0f32, -3.5, -0.0, 0.0, 0.25, 1.0, 7.0, 30.0];
        let x = Tensor::f32(vec![2, 4], vals.to_vec());
        for f in [silu_f as fn(f32) -> f32, sigmoid_f, softplus_f] {
            let got = unary(&x, f).unwrap();
            assert_eq!(got.shape, vec![2, 4]);
            let want: Vec<u32> = vals.iter().map(|&v| f(v).to_bits()).collect();
            let got: Vec<u32> = got.as_f32().unwrap().iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, want);
        }
    }

    /// The former serial `rms_norm` / `l2_norm` loops of `cpu.rs`, verbatim.
    fn serial_norm(x: &[f32], w: Option<&[f32]>, d: usize, eps: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        for r in 0..x.len() / d {
            let xs = &x[r * d..(r + 1) * d];
            let scale = match w {
                Some(_) => (xs.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt().recip(),
                None => (xs.iter().map(|v| v * v).sum::<f32>() + eps).sqrt().recip(),
            };
            for i in 0..d {
                out[r * d + i] = match w {
                    Some(w) if w.len() == d => xs[i] * scale * w[i],
                    Some(w) => xs[i] * scale * w[r * d + i],
                    None => xs[i] * scale,
                };
            }
        }
        out
    }

    #[test]
    fn regression_row_parallel_norms_keep_the_serial_bits() {
        // regression: rms_norm and l2_norm ran every row on one thread; rows now split
        // over the pool (a prefill's [512, 1024] is 32 tasks) and must keep the bits.
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (t, h, d) in [(1, 1, 1024), (3, 16, 128), (64, 1, 1024), (40, 8, 128), (5, 3, 7)] {
            let xs = bfi_gguf::synthetic_floats(t * h * d, 11);
            let x = Tensor::f32(vec![t, h, d], xs.clone());
            let w_row = bfi_gguf::synthetic_floats(d, 12);
            let w_all = bfi_gguf::synthetic_floats(t * h * d, 13);
            let got = super::rms_norm(&x, &Tensor::f32(vec![d], w_row.clone()), 1e-6).unwrap();
            assert_eq!(got.shape, vec![t, h, d]);
            assert_eq!(bits(got.as_f32().unwrap()), bits(&serial_norm(&xs, Some(&w_row), d, 1e-6)), "{t}x{h}x{d}");
            let got = super::rms_norm(&x, &Tensor::f32(vec![t, h, d], w_all.clone()), 1e-5).unwrap();
            assert_eq!(bits(got.as_f32().unwrap()), bits(&serial_norm(&xs, Some(&w_all), d, 1e-5)), "{t}x{h}x{d} per-row weight");
            let got = super::l2_norm(&x, 1e-6).unwrap();
            assert_eq!(bits(got.as_f32().unwrap()), bits(&serial_norm(&xs, None, d, 1e-6)), "{t}x{h}x{d} l2");
        }
    }

    #[test]
    fn softmax_row_weights_only_finite_scores() {
        let mut row = [1.0, f32::NEG_INFINITY, 1.0, f32::NAN];
        softmax_row(&mut row);
        assert_eq!(row, [0.5, 0.0, 0.5, 0.0]);
        let mut masked = [f32::NEG_INFINITY; 3];
        softmax_row(&mut masked);
        assert_eq!(masked, [0.0; 3], "a fully masked row is all zeros, not NaN");
        let mut inf = [1.0, f32::INFINITY, 2.0];
        softmax_row(&mut inf);
        assert_eq!(inf, [0.0; 3], "+inf weighs 0 and zeroes the finite scores");
    }
}

#[cfg(test)]
#[path = "elementwise_simd_tests.rs"]
mod simd_tests;
