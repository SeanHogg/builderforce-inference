//! The fused [`Backend`] ops as compositions of the basic ones: every backend's
//! default, and the CPU backend's path for the shapes it does not fuse.

use anyhow::ensure;

use crate::backend::Backend;
use crate::error::CoreError;
use crate::tensor::{Storage, Tensor};

pub(crate) fn matmul_swiglu<B: Backend + ?Sized>(b: &B, gate: &Tensor, up: &Tensor, x: &Tensor) -> anyhow::Result<Tensor> {
    let g = b.matmul_q(gate, x)?;
    let u = b.matmul_q(up, x)?;
    b.swiglu(&g, &u)
}

pub(crate) fn matmul_add<B: Backend + ?Sized>(b: &B, w: &Tensor, x: &Tensor, residual: &Tensor) -> anyhow::Result<Tensor> {
    let y = b.matmul_q(w, x)?;
    b.add(residual, &y)
}

/// `(cap, hkv, d)` of a KV cache and `(t, hkv, d)` of the rows stored into it at
/// `offset`, checked against each other.
pub(crate) fn kv_dims(cache: &Tensor, offset: usize, rows: &Tensor) -> anyhow::Result<(usize, usize, usize)> {
    let (cs, rs) = (cache.shape.as_slice(), rows.shape.as_slice());
    ensure!(cs.len() == 3 && rs.len() == 3, shape_err(format!("KV tensors must be rank-3, cache {cs:?} rows {rs:?}")));
    ensure!(cs[1..] == rs[1..], shape_err(format!("KV head layout mismatch cache={cs:?} rows={rs:?}")));
    ensure!(offset + rs[0] <= cs[0], shape_err(format!("KV write overflow: offset={offset} t={} cap={}", rs[0], cs[0])));
    Ok((rs[0], rs[1], rs[2]))
}

/// Copy F32 `rows` into an F32 cache.
pub(crate) fn kv_store_f32(cache: &mut Tensor, offset: usize, rows: &Tensor) -> anyhow::Result<()> {
    let (t, h, d) = kv_dims(cache, offset, rows)?;
    let row = h * d;
    let src = rows.as_f32()?;
    let dst = cache.as_f32_mut()?;
    dst[offset * row..(offset + t) * row].copy_from_slice(&src[..t * row]);
    Ok(())
}

/// The first `n_kv` rows of an F32 cache, copied, then [`Backend::attention`].
pub(crate) fn attention_cached<B: Backend + ?Sized>(
    b: &B,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n_kv: usize,
) -> anyhow::Result<Tensor> {
    let prefix = |t: &Tensor| -> anyhow::Result<Tensor> {
        let s = t.shape.as_slice();
        ensure!(s.len() == 3 && n_kv <= s[0], shape_err(format!("KV prefix {n_kv} of {s:?}")));
        let data = match &t.storage {
            Storage::F32(v) => v,
            Storage::Quant { .. } | Storage::Interleaved(_) => anyhow::bail!("attention_cached: this backend reads F32 KV caches only, got {:?}", t.dtype),
        };
        Ok(Tensor::f32(vec![n_kv, s[1], s[2]], data[..n_kv * s[1] * s[2]].to_vec()))
    };
    b.attention(q, &prefix(k)?, &prefix(v)?, true)
}

fn shape_err(msg: String) -> CoreError {
    CoreError::Shape { op: "kv", msg }
}
