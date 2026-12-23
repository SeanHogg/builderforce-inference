//! The recurrent-layer ops (qwen35 / Bonsai gated-delta layers): the causal depthwise
//! conv over time and the gated delta-rule state step.

use anyhow::bail;

use super::{parse_bth, shape_err, sigmoid_f};
use crate::backend::GatedDeltaParams;
use crate::tensor::Tensor;

pub(super) fn conv1d_causal(x: &Tensor, kernel: &Tensor) -> anyhow::Result<Tensor> {
    let x_f = x.as_f32()?;
    let k_f = kernel.as_f32()?;
    if x.shape.len() != 2 {
        return Err(shape_err(
            "conv1d_causal",
            format!("x expected [tokens, channels], got {:?}", x.shape),
        ));
    }
    let tokens = x.shape[0];
    let channels = x.shape[1];
    let (k_ch, k_len) = match kernel.shape.as_slice() {
        &[len] => (1usize, len),
        &[ch, len] => (ch, len),
        other => {
            return Err(shape_err(
                "conv1d_causal",
                format!("kernel expected [k_len] or [channels, k_len], got {other:?}"),
            ))
        }
    };
    if k_len == 0 {
        bail!("conv1d_causal: empty kernel");
    }
    if k_ch != 1 && k_ch != channels {
        return Err(shape_err(
            "conv1d_causal",
            format!("kernel channels {k_ch} vs x {channels}"),
        ));
    }
    let broadcast = k_ch == 1 && channels > 1 && kernel.shape.len() == 1;
    let mut out = vec![0.0f32; tokens * channels];
    for t in 0..tokens {
        for c in 0..channels {
            let mut acc = 0.0f32;
            for k in 0..k_len {
                let src_t = t as isize - k as isize;
                if src_t < 0 {
                    continue;
                }
                let xv = x_f[src_t as usize * channels + c];
                let kv = if broadcast || kernel.shape.len() == 1 {
                    k_f[k]
                } else {
                    k_f[c * k_len + k]
                };
                acc += kv * xv;
            }
            out[t * channels + c] = acc;
        }
    }
    Ok(Tensor::f32(vec![tokens, channels], out))
}

pub(super) fn gated_delta_step(p: GatedDeltaParams<'_>) -> anyhow::Result<Tensor> {
    let q = p.q.as_f32()?;
    let k = p.k.as_f32()?;
    let v = p.v.as_f32()?;
    let g = p.g.as_f32()?;
    let beta = p.beta.as_f32()?;
    let (tq, hq, d) = parse_bth(p.q, "gated_delta q")?;
    let (tk, hkv, dk) = parse_bth(p.k, "gated_delta k")?;
    let (tv, hv, dv) = parse_bth(p.v, "gated_delta v")?;
    if tq != tk || tq != tv {
        return Err(shape_err("gated_delta", "q/k/v token counts differ"));
    }
    if d != dk || d != dv || hkv != hv {
        return Err(shape_err("gated_delta", "q/k/v head or dim mismatch"));
    }
    if hq % hkv != 0 {
        return Err(shape_err("gated_delta", format!("hq {hq} % hkv {hkv} != 0")));
    }
    if p.state.shape.as_slice() != [hkv, d, d] {
        return Err(shape_err(
            "gated_delta",
            format!("state expected [{hkv}, {d}, {d}], got {:?}", p.state.shape),
        ));
    }
    let state = p.state.as_f32_mut()?;
    let group = hq / hkv;
    let mut out = vec![0.0f32; tq * hq * d];

    for t in 0..tq {
        for h in 0..hkv {
            let decay = sigmoid_f(scalar_at(g, t, h, tq, hkv, "g")?);
            let b = scalar_at(beta, t, h, tq, hkv, "beta")?;
            let sbase = h * d * d;
            let kbase = (t * hkv + h) * d;
            let vbase = (t * hkv + h) * d;
            for i in 0..d {
                let ki = k[kbase + i];
                for j in 0..d {
                    let idx = sbase + i * d + j;
                    state[idx] = state[idx] * decay + ki * v[vbase + j] * b;
                }
            }
            for gq in 0..group {
                let qh = h * group + gq;
                let qbase = (t * hq + qh) * d;
                for j in 0..d {
                    let mut s = 0.0f32;
                    for i in 0..d {
                        s += q[qbase + i] * state[sbase + i * d + j];
                    }
                    out[qbase + j] = s;
                }
            }
        }
    }
    Ok(Tensor::f32(vec![tq, hq, d], out))
}

fn scalar_at(data: &[f32], t: usize, h: usize, n_tokens: usize, n_heads: usize, what: &str) -> anyhow::Result<f32> {
    let n = data.len();
    if n == n_tokens * n_heads {
        return Ok(data[t * n_heads + h]);
    }
    if n_heads > 0 && n.is_multiple_of(n_tokens * n_heads) {
        let inner = n / (n_tokens * n_heads);
        return Ok(data[(t * n_heads + h) * inner]);
    }
    if n == 1 {
        return Ok(data[0]);
    }
    Err(shape_err(
        "gated_delta",
        format!("{what} len {n} does not match tokens={n_tokens} heads={n_heads}"),
    ))
}
