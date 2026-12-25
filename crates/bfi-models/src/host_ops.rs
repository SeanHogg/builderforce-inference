//! Host-side tensor steps the config-driven dense decoder needs and the [`bfi_core::Backend`]
//! has no op for: GeGLU (llama.cpp's fp16-table GELU), a scalar scale, splitting a fused
//! weight by rows, and sliding-window attention over a KV cache. Every backend keeps its
//! tensors in host storage ([`Storage`]), so these run on any of them.

use anyhow::{bail, ensure};
use bfi_core::{Backend, Pin, Storage, Tensor};
use bfi_gguf::{f16_to_f32, f32_to_f16};

use crate::tutil;

const SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_COEF_A: f32 = 0.044_715;

/// ggml's tanh GELU (`ggml_gelu_f32`).
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x)).tanh())
}

/// One GeGLU element as llama.cpp's CPU `ggml_vec_geglu_f32` computes it: `gelu(g) · u`,
/// where `gelu` reads the fp16 table (`g` rounded to f16, the result rounded to f16), 0
/// at `g ≤ -10` and `g` at `g ≥ 10`.
pub(crate) fn geglu_one(g: f32, u: f32) -> f32 {
    if g <= -10.0 {
        0.0
    } else if g >= 10.0 {
        g * u
    } else {
        let g16 = f16_to_f32(f32_to_f16(g));
        f16_to_f32(f32_to_f16(gelu_tanh(g16))) * u
    }
}

/// `gelu(gate) ⊙ up` over two F32 tensors of one shape.
pub(crate) fn geglu(gate: &Tensor, up: &Tensor) -> anyhow::Result<Tensor> {
    ensure!(gate.shape == up.shape, "geglu: gate {:?} != up {:?}", gate.shape, up.shape);
    let (g, u) = (tutil::as_f32(gate)?, tutil::as_f32(up)?);
    let out = g.iter().zip(u).map(|(&g, &u)| geglu_one(g, u)).collect();
    Ok(tutil::f32_tensor(gate.shape.clone(), out))
}

/// `x · s`, in place (F32 only).
pub(crate) fn scale_in_place(x: &mut Tensor, s: f32) -> anyhow::Result<()> {
    for v in x.as_f32_mut()? {
        *v *= s;
    }
    Ok(())
}

/// Split a `[n_out, n_in]` weight (F32 or packed) into consecutive row blocks of `rows`
/// each, re-uploaded through `b`. GGUF rows are whole blocks, so a packed split is a byte
/// split. Phi-3's fused `attn_qkv` and `ffn_up` load this way.
pub(crate) fn split_rows(b: &dyn Backend, w: &Tensor, rows: &[usize]) -> anyhow::Result<Vec<Tensor>> {
    ensure!(w.shape.len() == 2, "split_rows: expected [n_out, n_in], got {:?}", w.shape);
    let (n_out, n_in) = (w.shape[0], w.shape[1]);
    let total: usize = rows.iter().sum();
    ensure!(total == n_out, "split_rows: {rows:?} sum {total} != n_out {n_out}");
    let mut start = 0;
    let mut out = Vec::with_capacity(rows.len());
    for &r in rows {
        let shape = [r, n_in];
        out.push(match &w.storage {
            Storage::F32(v) => b.upload_f32(&shape, &v[start * n_in..(start + r) * n_in])?,
            Storage::Quant { bytes, .. } => {
                let row = bytes.len() / n_out;
                b.upload_quant(&shape, w.dtype, &bytes[start * row..(start + r) * row])?
            }
        });
        start += r;
    }
    Ok(out)
}

/// Rows `start..start + len` of a `[cap, hkv, d]` KV cache, in its own type.
pub(crate) fn cache_rows(cache: &Tensor, start: usize, len: usize) -> anyhow::Result<Tensor> {
    let s = cache.shape.as_slice();
    ensure!(s.len() == 3 && start + len <= s[0], "cache_rows {start}+{len} of {s:?}");
    let storage = match &cache.storage {
        Storage::F32(v) => {
            let row = s[1] * s[2];
            Storage::F32(v[start * row..(start + len) * row].to_vec())
        }
        Storage::Quant { ggml_id, bytes, .. } => {
            let row = bytes.len() / s[0];
            Storage::Quant { ggml_id: *ggml_id, pin: Pin::NONE, bytes: bytes[start * row..(start + len) * row].to_vec() }
        }
    };
    Ok(Tensor { shape: vec![len, s[1], s[2]], dtype: cache.dtype, storage })
}

/// The first key a query at absolute position `p` sees under a sliding window of `w`
/// (llama.cpp `LLAMA_SWA_TYPE_STANDARD`: key `p0` is masked when `p - p0 >= w`).
pub(crate) fn window_start(p: usize, w: usize) -> usize {
    (p + 1).saturating_sub(w)
}

/// Causal attention of `q` (`[t, hq, d]`, rows at positions `n_past..n_past + t`) over the
/// caches, each query row seeing only the last `w` keys up to its own position.
///
/// Queries go in chunks of at most `w`: a chunk at positions `p0..=p1` shares ONE K/V
/// slice, keys `window_start(p0)..=p1`, and one [`Backend::attention_cached_window`] call
/// masks each row to its own window. A backend without it attends row by row
/// ([`per_query_attention`]); both give every row the same bits.
pub(crate) fn windowed_attention(
    b: &dyn Backend,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n_past: usize,
    w: usize,
) -> anyhow::Result<Tensor> {
    match chunked_attention(b, q, k, v, n_past, w)? {
        Some(out) => Ok(out),
        None => per_query_attention(b, q, k, v, n_past, w),
    }
}

/// [`windowed_attention`] by chunks of at most `w` queries; `None` when the backend has
/// no windowed attention (known at the first chunk, before any work is kept).
pub(crate) fn chunked_attention(
    b: &dyn Backend,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n_past: usize,
    w: usize,
) -> anyhow::Result<Option<Tensor>> {
    let s = q.shape.as_slice();
    ensure!(s.len() == 3 && w > 0, "windowed_attention: q {s:?}, window {w}");
    let (t, row) = (s[0], s[1] * s[2]);
    let qs = tutil::as_f32(q)?;
    let mut out = Vec::with_capacity(t * row);
    for j0 in (0..t).step_by(w) {
        let c = w.min(t - j0);
        let (p0, p1) = (n_past + j0, n_past + j0 + c - 1);
        let start = window_start(p0, w);
        let len = p1 + 1 - start;
        let qc = tutil::f32_tensor(vec![c, s[1], s[2]], qs[j0 * row..(j0 + c) * row].to_vec());
        let Some(o) = b.attention_cached_window(&qc, &cache_rows(k, start, len)?, &cache_rows(v, start, len)?, len, w)? else {
            return Ok(None);
        };
        extend_f32(&mut out, o)?;
    }
    let hd = out.len() / t.max(1);
    Ok(Some(tutil::f32_tensor(vec![t, hd / s[2], s[2]], out)))
}

fn extend_f32(out: &mut Vec<f32>, o: Tensor) -> anyhow::Result<()> {
    match o.storage {
        Storage::F32(d) => out.extend_from_slice(&d),
        Storage::Quant { .. } => bail!("windowed_attention: attention returned a packed tensor"),
    }
    Ok(())
}

/// [`windowed_attention`] one query row at a time, each over its own window's K/V rows.
pub(crate) fn per_query_attention(
    b: &dyn Backend,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n_past: usize,
    w: usize,
) -> anyhow::Result<Tensor> {
    let s = q.shape.as_slice();
    ensure!(s.len() == 3 && w > 0, "windowed_attention: q {s:?}, window {w}");
    let (t, row) = (s[0], s[1] * s[2]);
    let qs = tutil::as_f32(q)?;
    let mut out = Vec::with_capacity(t * row);
    for j in 0..t {
        let p = n_past + j;
        let start = window_start(p, w);
        let len = p + 1 - start;
        let qj = tutil::f32_tensor(vec![1, s[1], s[2]], qs[j * row..(j + 1) * row].to_vec());
        let o = b.attention_cached(&qj, &cache_rows(k, start, len)?, &cache_rows(v, start, len)?, len)?;
        extend_f32(&mut out, o)?;
    }
    let hd = out.len() / t.max(1);
    Ok(tutil::f32_tensor(vec![t, hd / s[2], s[2]], out))
}

#[cfg(test)]
#[path = "host_ops_tests.rs"]
mod tests;
