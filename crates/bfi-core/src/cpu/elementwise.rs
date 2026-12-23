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
