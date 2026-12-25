//! The recurrent-layer ops (qwen35 / Bonsai gated-delta layers): the causal depthwise
//! conv over time and the gated delta-rule state step. Both follow ggml's CPU kernels
//! (`ggml_ssm_conv`, `ggml_gated_delta_net`), so a GGUF's weights mean the same here.

use anyhow::bail;

use super::elementwise::map_rows;
use super::{parse_bth, shape_err};
use crate::backend::GatedDeltaParams;
use crate::simd::expf::exp;
use crate::tensor::Tensor;
use crate::{par, simd};

/// `out[t][c] = Σ_k kernel[c][k] · x[t - (k_len - 1 - k)][c]`: `kernel[c][0]` weighs the
/// OLDEST row of the window and the last entry row `t` itself (ggml's order). Rows before
/// the first count as zero. The terms are added oldest first.
pub(super) fn conv1d_causal(x: &Tensor, kernel: &Tensor) -> anyhow::Result<Tensor> {
    let x_f = x.as_f32()?;
    let k_f = kernel.as_f32()?;
    let &[_, channels] = x.shape.as_slice() else {
        return Err(shape_err(
            "conv1d_causal",
            format!("x expected [tokens, channels], got {:?}", x.shape),
        ));
    };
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
    if channels == 0 {
        return Ok(x.clone());
    }
    // One kernel shared by every channel is read at stride 0.
    let stride = if k_ch == 1 { 0 } else { k_len };
    map_rows(x, channels, |t, _, dst| {
        for k in k_len.saturating_sub(t + 1)..k_len {
            let src_t = t + 1 + k - k_len;
            let src = &x_f[src_t * channels..(src_t + 1) * channels];
            for (c, (o, &xv)) in dst.iter_mut().zip(src).enumerate() {
                *o += xv * k_f[c * stride + k];
            }
        }
    })
}

/// The gated delta net over `n_tokens` tokens, one state matrix `M` per V head. For each
/// token, in order (ggml's `ggml_gated_delta_net`):
///
/// ```text
/// M    = M · exp(g)
/// M   += (v - M·k) · beta ⊗ k
/// out  = M·q / √d
/// ```
///
/// `M` is stored a row per component of `v`. V head `h` reads Q/K head `h % n_k_heads`.
/// Heads are independent, so they split over the pool; a head's tokens run in order, so
/// the bits depend neither on the thread count nor on how a sequence is cut into calls.
pub(super) fn gated_delta_step(p: GatedDeltaParams<'_>) -> anyhow::Result<Tensor> {
    let (q, k, v) = (p.q.as_f32()?, p.k.as_f32()?, p.v.as_f32()?);
    let (g, beta) = (p.g.as_f32()?, p.beta.as_f32()?);
    let (n_tokens, n_k_heads, d) = parse_bth(p.q, "gated_delta q")?;
    let (tv, n_heads, dv) = parse_bth(p.v, "gated_delta v")?;
    let k_dims = parse_bth(p.k, "gated_delta k")?;
    if k_dims != (n_tokens, n_k_heads, d) || (tv, dv) != (n_tokens, d) {
        return Err(shape_err(
            "gated_delta",
            format!("q {:?}, k {:?}, v {:?} disagree", p.q.shape, p.k.shape, p.v.shape),
        ));
    }
    if n_k_heads == 0 || n_heads % n_k_heads != 0 {
        return Err(shape_err("gated_delta", format!("{n_heads} V heads over {n_k_heads} Q/K heads")));
    }
    for (x, what) in [(g, "g"), (beta, "beta")] {
        if x.len() != n_tokens * n_heads {
            return Err(shape_err(
                "gated_delta",
                format!("{what} len {} is not tokens={n_tokens} × heads={n_heads}", x.len()),
            ));
        }
    }
    if p.state.shape.as_slice() != [n_heads, d, d] {
        return Err(shape_err(
            "gated_delta",
            format!("state expected [{n_heads}, {d}, {d}], got {:?}", p.state.shape),
        ));
    }
    let shape = vec![n_tokens, n_heads, d];
    let mut by_head = vec![0.0f32; n_tokens * n_heads * d];
    if by_head.is_empty() {
        return Ok(Tensor::f32(shape, by_head));
    }

    let scale = (d as f32).sqrt().recip();
    let tasks: Vec<_> = p
        .state
        .as_f32_mut()?
        .chunks_exact_mut(d * d)
        .zip(by_head.chunks_exact_mut(n_tokens * d))
        .enumerate()
        .collect();
    par::for_each_task(par::Pool::for_tokens(n_tokens), tasks, |(h, (m, outs))| {
        for (t, out) in outs.chunks_exact_mut(d).enumerate() {
            let (at, at_qk) = (t * n_heads + h, (t * n_k_heads + h % n_k_heads) * d);
            let (q, k) = (&q[at_qk..at_qk + d], &k[at_qk..at_qk + d]);
            let (decay, b) = (exp(g[at]), beta[at]);
            for ((row, o), &vj) in m.chunks_exact_mut(d).zip(out).zip(&v[at * d..(at + 1) * d]) {
                row.iter_mut().for_each(|s| *s *= decay);
                let delta = (vj - simd::dot_f32(row, k)) * b;
                simd::axpy(row, delta, k);
                *o = simd::dot_f32(row, q) * scale;
            }
        }
    });
    if n_tokens == 1 || n_heads == 1 {
        return Ok(Tensor::f32(shape, by_head));
    }
    let mut out = Vec::with_capacity(by_head.len());
    for t in 0..n_tokens {
        for head in by_head.chunks_exact(n_tokens * d) {
            out.extend_from_slice(&head[t * d..(t + 1) * d]);
        }
    }
    Ok(Tensor::f32(shape, out))
}

#[cfg(test)]
#[path = "recurrent_tests.rs"]
mod tests;
