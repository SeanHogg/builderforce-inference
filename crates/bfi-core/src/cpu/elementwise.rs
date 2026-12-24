//! The scalar activations and the broadcasting binary op of the CPU backend.

use super::{shape_err, tokens};
use crate::par;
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
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

pub(super) fn silu_f(x: f32) -> f32 {
    x * sigmoid_f(x)
}

pub(super) fn softplus_f(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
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
    let mut max = f32::NEG_INFINITY;
    for &v in row.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for score in row.iter_mut() {
        if score.is_finite() {
            *score = (*score - max).exp();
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
