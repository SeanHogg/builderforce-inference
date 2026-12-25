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
    if d == 0 {
        return Ok(Tensor::f32(vec![tq, hq, d], out));
    }

    // Both passes walk the state row by row. An output value still adds its `q[i] · state[i][j]`
    // terms in order of `i`, from 0, so it has the bits of a sum down column `j`.
    for t in 0..tq {
        for h in 0..hkv {
            let decay = sigmoid_f(scalar_at(g, t, h, tq, hkv, "g")?);
            let b = scalar_at(beta, t, h, tq, hkv, "beta")?;
            let head = &mut state[h * d * d..(h + 1) * d * d];
            let kv = (t * hkv + h) * d..(t * hkv + h + 1) * d;
            for (row, &ki) in head.chunks_exact_mut(d).zip(&k[kv.clone()]) {
                for (s, &vj) in row.iter_mut().zip(&v[kv.clone()]) {
                    *s = *s * decay + ki * vj * b;
                }
            }
            for gq in 0..group {
                let qh = h * group + gq;
                let at = (t * hq + qh) * d..(t * hq + qh + 1) * d;
                for (row, &qi) in head.chunks_exact(d).zip(&q[at.clone()]) {
                    for (o, &s) in out[at.clone()].iter_mut().zip(row) {
                        *o += qi * s;
                    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_gguf::synthetic_floats;

    #[test]
    fn regression_walking_the_state_by_rows_keeps_the_column_sums_bits() {
        // regression: each output value summed down a column of the state, a stride of `d`
        // floats per term. The state is now walked by rows; every output and state value
        // must keep the bits of the former loops, copied here.
        for d in [4usize, 32, 128] {
            let (tq, hq, hkv) = (3, 4, 2);
            let input = |heads: usize, seed| Tensor::f32(vec![tq, heads, d], synthetic_floats(tq * heads * d, seed));
            let (q, k, v) = (input(hq, 1), input(hkv, 2), input(hkv, 3));
            let per_head = |seed| Tensor::f32(vec![tq, hkv], synthetic_floats(tq * hkv, seed));
            let (g, beta) = (per_head(4), per_head(5));
            let mut state = Tensor::f32(vec![hkv, d, d], synthetic_floats(hkv * d * d, 6));
            let mut want_state = state.as_f32().unwrap().to_vec();
            let got = gated_delta_step(GatedDeltaParams { q: &q, k: &k, v: &v, g: &g, beta: &beta, state: &mut state }).unwrap();

            let [q, k, v, g, beta] = [&q, &k, &v, &g, &beta].map(|x| x.as_f32().unwrap());
            let mut want = vec![0.0f32; tq * hq * d];
            for (t, h) in (0..tq).flat_map(|t| (0..hkv).map(move |h| (t, h))) {
                let (kv, group) = (t * hkv + h, hq / hkv);
                let (decay, b) = (sigmoid_f(g[kv]), beta[kv]);
                for (i, j) in (0..d).flat_map(|i| (0..d).map(move |j| (i, j))) {
                    let idx = h * d * d + i * d + j;
                    want_state[idx] = want_state[idx] * decay + k[kv * d + i] * v[kv * d + j] * b;
                }
                for qbase in (0..group).map(|gq| (t * hq + h * group + gq) * d) {
                    for j in 0..d {
                        let mut s = 0.0f32;
                        for i in 0..d {
                            s += q[qbase + i] * want_state[h * d * d + i * d + j];
                        }
                        want[qbase + j] = s;
                    }
                }
            }
            let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(got.as_f32().unwrap()), bits(&want), "d={d}");
            assert_eq!(bits(state.as_f32().unwrap()), bits(&want_state), "d={d}: state");
        }
    }
}
