//! The scalar activations and the broadcasting binary op of the CPU backend.

use super::shape_err;
use crate::tensor::Tensor;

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
    use super::softmax_row;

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
