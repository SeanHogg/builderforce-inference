//! Host-side tensor steps the config-driven dense decoder needs and the [`bfi_core::Backend`]
//! has no op for: GeGLU (llama.cpp's fp16-table GELU), a scalar scale, an in-place sum,
//! splitting a fused weight by rows, and sliding-window attention over a KV cache. Every backend
//! keeps its tensors in host storage ([`Storage`]), so these run on any of them.

use std::sync::OnceLock;

use anyhow::{anyhow, ensure};
use bfi_core::{for_each_row_step, zip_map_step, Backend, KeyWindow, Pin, Storage, Tensor};
use bfi_gguf::{f16_to_f32, f32_to_f16};

use crate::tutil;

const SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_COEF_A: f32 = 0.044_715;

#[cfg(test)]
thread_local! {
    /// [`gelu_tanh`] evaluations on this thread.
    static GELUS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Cache rows [`cache_rows`] copied on this thread.
    static ROWS_COPIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// ggml's tanh GELU (`ggml_gelu_f32`).
fn gelu_tanh(x: f32) -> f32 {
    #[cfg(test)]
    GELUS.with(|c| c.set(c.get() + 1));
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x)).tanh())
}

/// [`gelu_tanh`] of the f16 with bits `g`, rounded to f16 and widened: one entry of
/// llama.cpp's `ggml_table_gelu_f16`.
fn gelu_f16(g: u16) -> f32 {
    f16_to_f32(f32_to_f16(gelu_tanh(f16_to_f32(g))))
}

/// [`gelu_f16`] of every f16, indexed by its bits. Computed once a process.
fn gelu_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| (0..=u16::MAX).map(gelu_f16).collect())
}

/// Fewest elements a [`geglu`] reads [`gelu_table`] for. A real FFN row is wider; a toy
/// model's few elements are not worth its 65,536 entries. The bits are the same, except
/// that a NaN only stays a NaN.
const MIN_TABLE_ELEMS: usize = 1 << 10;

/// One GeGLU element as llama.cpp's CPU `ggml_vec_geglu_f32` computes it: `gelu(g) · u`,
/// where `gelu` is given `g` rounded to f16 ([`gelu_f16`] or its table), 0 at `g ≤ -10`
/// and `g` at `g ≥ 10`.
fn geglu_with(g: f32, u: f32, gelu: impl Fn(u16) -> f32) -> f32 {
    if g <= -10.0 {
        0.0
    } else if g >= 10.0 {
        g * u
    } else {
        gelu(f32_to_f16(g)) * u
    }
}

/// `gelu(gate) ⊙ up` over two F32 tensors of one shape, a long one split over the step's
/// threads. Elementwise, so the values do not depend on the split; a NaN stays a NaN, but
/// not always with the same bits.
pub(crate) fn geglu(gate: &Tensor, up: &Tensor) -> anyhow::Result<Tensor> {
    ensure!(gate.shape == up.shape, "geglu: gate {:?} != up {:?}", gate.shape, up.shape);
    let (g, u) = (tutil::as_f32(gate)?, tutil::as_f32(up)?);
    let n_tokens = gate.shape.first().copied().unwrap_or(0);
    let out = if g.len() < MIN_TABLE_ELEMS {
        g.iter().zip(u).map(|(&g, &u)| geglu_with(g, u, gelu_f16)).collect()
    } else {
        let table = gelu_table();
        zip_map_step(n_tokens, g, u, |&g, &u| geglu_with(g, u, |h| table[usize::from(h)]))
    };
    Ok(tutil::f32_tensor(gate.shape.clone(), out))
}

/// `x · s`, in place (F32 only).
pub(crate) fn scale_in_place(x: &mut Tensor, s: f32) -> anyhow::Result<()> {
    for v in x.as_f32_mut()? {
        *v *= s;
    }
    Ok(())
}

/// `x + y`, in place (F32 only): `y` is as long as `x`, or one row that every row of `x` gets.
/// Many rows are split over the step's threads.
pub(crate) fn add_in_place(x: &mut Tensor, y: &Tensor) -> anyhow::Result<()> {
    let row = x.shape.last().copied().unwrap_or(0);
    let added = tutil::as_f32(y)?;
    let one_for_all = added.len() == row;
    ensure!(!added.is_empty() && (one_for_all || added.len() == x.n_elems()), "add_in_place: {:?} to {:?}", y.shape, x.shape);
    let mut rows: Vec<(usize, &mut [f32])> = x.as_f32_mut()?.chunks_exact_mut(row).enumerate().collect();
    for_each_row_step(&mut rows, row, |(i, sum)| {
        let from = if one_for_all { added } else { &added[*i * row..][..row] };
        sum.iter_mut().zip(from).for_each(|(v, a)| *v += a);
    });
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
            Storage::Quant { .. } | Storage::Interleaved(_) => b.upload_quant(&shape, w.dtype, &w.packed_rows(start..start + r)?)?,
        });
        start += r;
    }
    Ok(out)
}

/// Rows `start..start + len` of a `[cap, hkv, d]` KV cache, in its own type.
pub(crate) fn cache_rows(cache: &Tensor, start: usize, len: usize) -> anyhow::Result<Tensor> {
    let s = cache.shape.as_slice();
    ensure!(s.len() == 3 && start + len <= s[0], "cache_rows {start}+{len} of {s:?}");
    #[cfg(test)]
    ROWS_COPIED.with(|c| c.set(c.get() + len));
    let storage = match &cache.storage {
        Storage::F32(v) => {
            let row = s[1] * s[2];
            Storage::F32(v[start * row..(start + len) * row].to_vec())
        }
        Storage::Quant { ggml_id, bytes, .. } => {
            let row = bytes.len() / s[0];
            Storage::Quant { ggml_id: *ggml_id, pin: Pin::NONE, bytes: bytes[start * row..(start + len) * row].to_vec() }
        }
        Storage::Interleaved(_) => anyhow::bail!("cache_rows: an interleaved weight is not a KV cache"),
    };
    Ok(Tensor { shape: vec![len, s[1], s[2]], dtype: cache.dtype, storage })
}

/// Causal attention of `q` (`[t, hq, d]`, rows at positions `n_past..n_past + t`) over the
/// caches, each query row seeing only the last `w` keys up to its own position.
///
/// Queries go in chunks of at most `w`: one [`Backend::attention_cached_window`] call a
/// chunk reads the caches in place and masks each row to its own window. A backend without
/// it attends row by row over copied windows ([`per_query_attention`]); both give every row
/// the same bits.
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
    // The whole step's token count goes with every chunk: it picks the thread pool.
    let window = KeyWindow { keys: w, n_tokens: q.shape.first().copied().unwrap_or(0) };
    by_chunks(q, n_past, w, |q, n_kv| b.attention_cached_window(q, k, v, n_kv, window))
}

/// The bytes [`by_chunks`] holds for a chunk of `chunk` rows of `row` values, besides all the
/// queries and outputs: its own of both.
pub(crate) fn chunk_bytes(chunk: usize, row: usize) -> u64 {
    (2 * std::mem::size_of::<f32>() as u64).saturating_mul(chunk as u64).saturating_mul(row as u64)
}

/// `q`'s rows (positions `n_past..`) in chunks of at most `chunk`, each given to
/// `attend(queries, n_kv)` with the cache rows up to its last query's; the outputs joined
/// to `[t, hq, d]`. No row is copied when one chunk is all of them. `None` as soon as
/// `attend` gives none.
fn by_chunks(
    q: &Tensor,
    n_past: usize,
    chunk: usize,
    attend: impl Fn(&Tensor, usize) -> anyhow::Result<Option<Tensor>>,
) -> anyhow::Result<Option<Tensor>> {
    let s = q.shape.as_slice();
    ensure!(s.len() == 3 && chunk > 0, "windowed_attention: q {s:?} by {chunk}");
    let (t, row) = (s[0], s[1] * s[2]);
    if (1..=chunk).contains(&t) {
        return attend(q, n_past + t);
    }
    let qs = tutil::as_f32(q)?;
    let mut out = Vec::with_capacity(t * row);
    for j0 in (0..t).step_by(chunk) {
        let c = chunk.min(t - j0);
        let qc = tutil::f32_tensor(vec![c, s[1], s[2]], qs[j0 * row..(j0 + c) * row].to_vec());
        let Some(o) = attend(&qc, n_past + j0 + c)? else {
            return Ok(None);
        };
        out.extend_from_slice(tutil::as_f32(&o)?);
    }
    Ok(Some(tutil::f32_tensor(vec![t, s[1], s[2]], out)))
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
    ensure!(w > 0, "windowed_attention: window {w}");
    let window = KeyWindow { keys: w, n_tokens: 1 };
    by_chunks(q, n_past, 1, |q, n_kv| {
        let start = window.first_key(n_kv - 1);
        let len = n_kv - start;
        b.attention_cached(q, &cache_rows(k, start, len)?, &cache_rows(v, start, len)?, len).map(Some)
    })?
    .ok_or_else(|| anyhow!("windowed_attention: no output"))
}

#[cfg(test)]
#[path = "host_ops_tests.rs"]
mod tests;
