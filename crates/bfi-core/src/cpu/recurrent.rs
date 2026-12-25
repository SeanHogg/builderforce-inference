//! The recurrent-layer ops (qwen35 / Bonsai gated-delta layers): the causal depthwise
//! conv over time and the gated delta-rule state step. Both follow ggml's CPU kernels
//! (`ggml_ssm_conv`, `ggml_gated_delta_net`), so a GGUF's weights mean the same here.

use super::elementwise::map_rows;
use super::{parse_bth, shape_err};
use crate::backend::GatedDeltaParams;
use crate::simd::expf::exp;
use crate::tensor::Tensor;
use crate::{par, simd};

/// Channels a decode step's conv runs at once: they fit the stack and the L1 cache.
const STEP_CHANNELS: usize = 64;

/// `out[t][c] = Σ_k kernel[k][c] · x[t - (k_len - 1 - k)][c]`: `kernel`'s first row weighs
/// the OLDEST row of the window and its last one row `t` itself (ggml's order). The rows
/// before `x` are `history`'s, those before them count as zero. Only `x`'s rows are
/// computed, and every row adds its terms oldest first, so the bits do not depend on how a
/// sequence is cut into calls.
pub(super) fn conv1d_causal(mut x: Tensor, kernel: &Tensor, history: &mut Option<Tensor>) -> anyhow::Result<Tensor> {
    let shape = |what: String| shape_err("conv1d_causal", what);
    let &[n, channels] = x.shape.as_slice() else {
        return Err(shape(format!("x expected [tokens, channels], got {:?}", x.shape)));
    };
    let &[k_len @ (1..), k_channels] = kernel.shape.as_slice() else {
        return Err(shape(format!("kernel expected [k_len, channels], got {:?}", kernel.shape)));
    };
    if k_channels != channels {
        return Err(shape(format!("kernel channels {k_channels} vs x {channels}")));
    }
    let held = match history.as_ref().map(|h| h.shape.as_slice()) {
        None => 0,
        Some(&[held, c]) if c == channels && held < k_len => held,
        Some(other) => return Err(shape(format!("history {other:?} for a kernel of {k_len} over {channels} channels"))),
    };
    if n == 0 || channels == 0 {
        return Ok(x);
    }
    let k_f = kernel.as_f32()?;
    if let Some(history) = history.as_mut().filter(|_| n == 1 && held + 1 == k_len) {
        conv_step(x.as_f32_mut()?, k_f, history.as_f32_mut()?);
        return Ok(x);
    }

    let before = history.as_ref().map(Tensor::as_f32).transpose()?.unwrap_or_default();
    let x_f = x.as_f32()?;
    // Row `r` of the history followed by `x`.
    let row = |r: usize| match r.checked_sub(held) {
        None => &before[r * channels..(r + 1) * channels],
        Some(r) => &x_f[r * channels..(r + 1) * channels],
    };
    let out = map_rows(&x, channels, |t, _, dst| {
        let end = held + t + 1;
        let first = end.saturating_sub(k_len);
        for (r, k) in (first..end).zip(k_f.chunks_exact(channels).skip(k_len - (end - first))) {
            add_product(dst, row(r), k);
        }
    })?;
    let total = held + n;
    let keep = total.min(k_len - 1);
    let mut kept = Vec::with_capacity(keep * channels);
    (total - keep..total).for_each(|r| kept.extend_from_slice(row(r)));
    *history = (keep > 0).then(|| Tensor::f32(vec![keep, channels], kept));
    Ok(out)
}

/// One token's conv in place, behind a full `history` (`k_len - 1` rows), which moves on by
/// this token: no allocation, and [`STEP_CHANNELS`] channels at a time, so each pass reads
/// short contiguous runs.
fn conv_step(x: &mut [f32], kernel: &[f32], history: &mut [f32]) {
    let channels = x.len();
    let held = history.len() / channels;
    for (chunk, x) in x.chunks_mut(STEP_CHANNELS).enumerate() {
        let at = chunk * STEP_CHANNELS;
        let of = |row: usize| row * channels + at..row * channels + at + x.len();
        let mut sum = [0.0f32; STEP_CHANNELS];
        let sum = &mut sum[..x.len()];
        for r in 0..held {
            add_product(sum, &history[of(r)], &kernel[of(r)]);
        }
        add_product(sum, x, &kernel[of(held)]);
        for r in 1..held {
            history.copy_within(of(r), of(r - 1).start);
        }
        if held > 0 {
            history[of(held - 1)].copy_from_slice(x);
        }
        x.copy_from_slice(sum);
    }
}

/// `out += x ⊙ k`, multiplied and added apart (never fused) wherever it runs.
fn add_product(out: &mut [f32], x: &[f32], k: &[f32]) {
    for ((o, &x), &k) in out.iter_mut().zip(x).zip(k) {
        *o += x * k;
    }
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
