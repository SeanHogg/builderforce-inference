use crate::backend::{Backend, GatedDeltaParams, RopeParams};
use crate::error::CoreError;
use crate::tensor::{n_elems_of, Pin, Storage, Tensor};
use crate::DType;
use anyhow::{anyhow, bail, Context};
use bfi_gguf::{dequant_tensor, lookup_type, GgmlType};
use crate::{compose, par};
use elementwise::{binary, sigmoid_f, silu_f, softmax_row, softplus_f};

mod attention;
mod elementwise;
mod gemv;
pub use gemv::row_gemv;
mod kv;
mod matmul;
mod qmatmul;
mod recurrent;
mod rope;

use crate::tensor::matmul_dims;
use matmul::{matmul_f32, matmul_fused, matmul_quant};

pub struct CpuBackend;

impl Backend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn alloc(&self, shape: &[usize], dtype: DType) -> anyhow::Result<Tensor> {
        if dtype == DType::F32 {
            let n = n_elems_of(shape);
            return Ok(Tensor::f32(shape.to_vec(), vec![0.0; n]));
        }
        let n = nbytes(shape, dtype)?;
        Ok(Tensor {
            shape: shape.to_vec(),
            dtype,
            storage: Storage::Quant {
                ggml_id: dtype.ggml_id(),
                pin: Pin::NONE,
                bytes: vec![0u8; n],
            },
        })
    }

    fn upload_f32(&self, shape: &[usize], data: &[f32]) -> anyhow::Result<Tensor> {
        let n = n_elems_of(shape);
        if data.len() != n {
            return Err(shape_err(
                "upload_f32",
                format!("data len {} != n_elems {n}", data.len()),
            ));
        }
        Ok(Tensor::f32(shape.to_vec(), data.to_vec()))
    }

    fn upload_quant(&self, shape: &[usize], dtype: DType, bytes: &[u8]) -> anyhow::Result<Tensor> {
        if dtype == DType::F32 {
            bail!("upload_quant: use upload_f32 for F32");
        }
        let n = nbytes(shape, dtype)?;
        if bytes.len() != n {
            return Err(shape_err(
                "upload_quant",
                format!("bytes {} != expected {n}", bytes.len()),
            ));
        }
        // The resident copy is what decode reads: lock it when asked (`BFI_MLOCK`).
        let resident = bytes.to_vec();
        let pin = Pin::new(bfi_gguf::lock_if_requested(&resident));
        Ok(Tensor {
            shape: shape.to_vec(),
            dtype,
            storage: Storage::Quant {
                ggml_id: dtype.ggml_id(),
                pin,
                bytes: resident,
            },
        })
    }

    fn dequant(&self, t: &Tensor) -> anyhow::Result<Tensor> {
        match &t.storage {
            Storage::F32(v) => Ok(Tensor::f32(t.shape.clone(), v.clone())),
            Storage::Quant { ggml_id, bytes, .. } => {
                let ty = ggml_ty(*ggml_id)?;
                let n = t.n_elems();
                let mut out = vec![0.0f32; n];
                dequant_tensor(ty, bytes, &mut out).map_err(|e| anyhow!("{e}"))?;
                Ok(Tensor::f32(t.shape.clone(), out))
            }
        }
    }

    fn matmul_q(&self, weights: &Tensor, x: &Tensor) -> anyhow::Result<Tensor> {
        let x_f = x.as_f32().context("matmul_q x")?;
        let (n_tokens, n_out, n_in) = matmul_dims(weights, x)?;
        // One token: the decode GEMV (`gemv`), the same row kernels in one team region.
        if let Some(mut outs) = gemv::matmul_many(&[weights], x)? {
            return outs.pop().context("matmul_q: gemv output");
        }
        let mut out = vec![0.0f32; n_tokens * n_out];
        match &weights.storage {
            Storage::F32(w) => matmul_f32(w, x_f, &mut out, n_out, n_in),
            Storage::Quant { ggml_id, bytes, .. } => {
                let ty = ggml_ty(*ggml_id)?;
                matmul_quant(ty, bytes, x_f, &mut out, n_tokens, n_out, n_in)?;
            }
        }
        Ok(Tensor::f32(vec![n_tokens, n_out], out))
    }

    fn rms_norm(&self, x: &Tensor, weight: &Tensor, eps: f32) -> anyhow::Result<Tensor> {
        let x_f = x.as_f32()?;
        let w = weight.as_f32()?;
        let d = last_dim(&x.shape)?;
        if w.len() != d && w.len() != x_f.len() {
            return Err(shape_err(
                "rms_norm",
                format!("weight len {} != last dim {d}", w.len()),
            ));
        }
        if x_f.len() % d != 0 {
            return Err(shape_err("rms_norm", "n_elems not divisible by last dim"));
        }
        let n_rows = x_f.len() / d;
        let mut out = vec![0.0f32; x_f.len()];
        let w_per_row = w.len() == d;
        for r in 0..n_rows {
            let xs = &x_f[r * d..(r + 1) * d];
            let mean_sq = xs.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let scale = (mean_sq + eps).sqrt().recip();
            let ws = if w_per_row {
                w
            } else {
                &w[r * d..(r + 1) * d]
            };
            for i in 0..d {
                out[r * d + i] = xs[i] * scale * ws[i];
            }
        }
        Ok(Tensor::f32(x.shape.clone(), out))
    }

    fn rope(&self, x: &mut Tensor, pos: &[i32], params: &RopeParams) -> anyhow::Result<()> {
        rope::rope_impl(x, pos, params, false)
    }

    fn rope_multi(&self, x: &mut Tensor, pos: &[i32], params: &RopeParams) -> anyhow::Result<()> {
        rope::rope_impl(x, pos, params, true)
    }

    fn softmax_inplace(&self, x: &mut Tensor) -> anyhow::Result<()> {
        let shape = x.shape.clone();
        let d = last_dim(&shape)?;
        let data = x.as_f32_mut()?;
        if d == 0 || data.is_empty() {
            return Ok(());
        }
        if data.len() % d != 0 {
            return Err(shape_err("softmax", "n_elems not divisible by last dim"));
        }
        data.chunks_mut(d).for_each(softmax_row);
        Ok(())
    }

    fn silu(&self, x: &Tensor) -> anyhow::Result<Tensor> {
        let x_f = x.as_f32()?;
        let out: Vec<f32> = par::map(par::Pool::for_tokens(tokens(x)), x_f, |&v| silu_f(v));
        Ok(Tensor::f32(x.shape.clone(), out))
    }

    fn swiglu(&self, gate: &Tensor, up: &Tensor) -> anyhow::Result<Tensor> {
        let g = gate.as_f32()?;
        let u = up.as_f32()?;
        if g.len() != u.len() {
            return Err(shape_err(
                "swiglu",
                format!("gate {} vs up {}", g.len(), u.len()),
            ));
        }
        let out: Vec<f32> = par::zip_map(par::Pool::for_tokens(tokens(gate)), g, u, |&gv, &uv| silu_f(gv) * uv);
        Ok(Tensor::f32(gate.shape.clone(), out))
    }

    fn sigmoid(&self, x: &Tensor) -> anyhow::Result<Tensor> {
        let x_f = x.as_f32()?;
        let out: Vec<f32> = par::map(par::Pool::for_tokens(tokens(x)), x_f, |&v| sigmoid_f(v));
        Ok(Tensor::f32(x.shape.clone(), out))
    }

    fn softplus(&self, x: &Tensor) -> anyhow::Result<Tensor> {
        let x_f = x.as_f32()?;
        let out: Vec<f32> = par::map(par::Pool::for_tokens(tokens(x)), x_f, |&v| softplus_f(v));
        Ok(Tensor::f32(x.shape.clone(), out))
    }

    fn l2_norm(&self, x: &Tensor, eps: f32) -> anyhow::Result<Tensor> {
        let x_f = x.as_f32()?;
        let d = last_dim(&x.shape)?;
        if d == 0 {
            return Ok(Tensor::f32(x.shape.clone(), x_f.to_vec()));
        }
        if x_f.len() % d != 0 {
            return Err(shape_err("l2_norm", "n_elems not divisible by last dim"));
        }
        let mut out = vec![0.0f32; x_f.len()];
        for (src, dst) in x_f.chunks(d).zip(out.chunks_mut(d)) {
            let n2: f32 = src.iter().map(|v| v * v).sum();
            let inv = (n2 + eps).sqrt().recip();
            for i in 0..d {
                dst[i] = src[i] * inv;
            }
        }
        Ok(Tensor::f32(x.shape.clone(), out))
    }

    fn conv1d_causal(&self, x: &Tensor, kernel: &Tensor) -> anyhow::Result<Tensor> {
        recurrent::conv1d_causal(x, kernel)
    }

    fn gated_delta_step(&self, p: GatedDeltaParams<'_>) -> anyhow::Result<Tensor> {
        recurrent::gated_delta_step(p)
    }

    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> anyhow::Result<Tensor> {
        let (tq, hq, d) = parse_bth(q, "attention q")?;
        let (tk, hkv, dk) = parse_bth(k, "attention k")?;
        let (tv, hv, dv) = parse_bth(v, "attention v")?;
        if d != dk || d != dv {
            return Err(shape_err("attention", "head dim mismatch"));
        }
        if tk != tv || hkv != hv {
            return Err(shape_err("attention", "k/v shape mismatch"));
        }
        if hq % hkv != 0 {
            return Err(shape_err("attention", format!("hq {hq} % hkv {hkv} != 0")));
        }
        let out = attention::attention_rows(
            q.as_f32()?,
            k.as_f32()?,
            v.as_f32()?,
            (tq, hq, d),
            (tk, hkv),
            causal,
        );
        Ok(Tensor::f32(vec![tq, hq, d], out))
    }

    fn add(&self, a: &Tensor, b: &Tensor) -> anyhow::Result<Tensor> {
        binary(a, b, |x, y| x + y, "add")
    }

    fn mul(&self, a: &Tensor, b: &Tensor) -> anyhow::Result<Tensor> {
        binary(a, b, |x, y| x * y, "mul")
    }

    fn get_rows(&self, weight: &Tensor, ids: &[i32]) -> anyhow::Result<Tensor> {
        if weight.shape.len() < 2 {
            return Err(shape_err(
                "get_rows",
                format!("weight expected [n_vocab, n_embd], got {:?}", weight.shape),
            ));
        }
        let n_vocab = weight.shape[0];
        let n_embd = weight.n_elems() / n_vocab;
        if n_embd * n_vocab != weight.n_elems() {
            return Err(shape_err("get_rows", "weight n_elems not n_vocab * n_embd"));
        }
        let mut out = vec![0.0f32; ids.len() * n_embd];
        match &weight.storage {
            Storage::F32(w) => {
                for (r, &id) in ids.iter().enumerate() {
                    let i = row_index(id, n_vocab)?;
                    out[r * n_embd..(r + 1) * n_embd]
                        .copy_from_slice(&w[i * n_embd..(i + 1) * n_embd]);
                }
            }
            Storage::Quant { ggml_id, bytes, .. } => {
                let ty = ggml_ty(*ggml_id)?;
                let row_bytes = ty
                    .bytes_for_elems(n_embd as u64)
                    .ok_or_else(|| anyhow!("get_rows: n_embd {n_embd} not a multiple of block"))?
                    as usize;
                for (r, &id) in ids.iter().enumerate() {
                    let i = row_index(id, n_vocab)?;
                    let src = &bytes[i * row_bytes..(i + 1) * row_bytes];
                    dequant_tensor(ty, src, &mut out[r * n_embd..(r + 1) * n_embd])
                        .map_err(|e| anyhow!("{e}"))?;
                }
            }
        }
        Ok(Tensor::f32(vec![ids.len(), n_embd], out))
    }

    fn matmul_many(&self, ws: &[&Tensor], x: &Tensor) -> anyhow::Result<Vec<Tensor>> {
        match gemv::matmul_many(ws, x)? {
            Some(outs) => Ok(outs),
            None => ws.iter().map(|w| self.matmul_q(w, x)).collect(),
        }
    }

    fn matmul_swiglu(&self, gate: &Tensor, up: &Tensor, x: &Tensor) -> anyhow::Result<Tensor> {
        match gemv::matmul_swiglu(gate, up, x)? {
            Some(out) => Ok(out),
            None => match matmul_fused(&[gate, up], x, gemv::Epilogue::SwiGlu)? {
                Some(out) => {
                    let (n_tokens, n_out, _) = matmul_dims(gate, x)?;
                    Ok(Tensor::f32(vec![n_tokens, n_out], out))
                }
                None => compose::matmul_swiglu(self, gate, up, x),
            },
        }
    }

    fn matmul_add(&self, w: &Tensor, x: &Tensor, residual: &Tensor) -> anyhow::Result<Tensor> {
        match gemv::matmul_add(w, x, residual)? {
            Some(out) => Ok(out),
            None => match matmul_fused(&[w], x, gemv::Epilogue::Add(residual.as_f32()?))? {
                Some(out) => Ok(Tensor::f32(residual.shape.clone(), out)),
                None => compose::matmul_add(self, w, x, residual),
            },
        }
    }

    fn kv_store(&self, cache: &mut Tensor, offset: usize, rows: &Tensor) -> anyhow::Result<()> {
        kv::store(cache, offset, rows)
    }

    fn attention_cached(&self, q: &Tensor, k: &Tensor, v: &Tensor, n_kv: usize) -> anyhow::Result<Tensor> {
        kv::attention(q, k, v, n_kv)
    }
}

pub(super) fn shape_err(op: &'static str, msg: impl Into<String>) -> anyhow::Error {
    CoreError::Shape {
        op,
        msg: msg.into(),
    }
    .into()
}

pub(super) fn ggml_ty(id: u32) -> anyhow::Result<&'static GgmlType> {
    lookup_type(id).ok_or_else(|| CoreError::UnknownType(id).into())
}

fn nbytes(shape: &[usize], dtype: DType) -> anyhow::Result<usize> {
    let n = n_elems_of(shape) as u64;
    let ty = ggml_ty(dtype.ggml_id())?;
    ty.bytes_for_elems(n)
        .map(|b| b as usize)
        .ok_or_else(|| anyhow!("n_elems {n} is not a multiple of {} block {}", ty.name, ty.block_elems))
}

/// The tokens an activation covers: its leading dim (`[t, ...]`), 1 for a vector. Picks
/// an elementwise op's pool (`par::Pool::for_tokens`), the same as the step's matmuls.
/// Contract: an activation's leading dim IS its token dim. Every caller (the FFN's
/// swiglu, qwen35's gate/beta `[t, n_kv]`) passes token rows. A tensor led by another
/// dim would only pick a different pool; the bits are elementwise, so they never change.
fn tokens(x: &Tensor) -> usize {
    if x.shape.len() > 1 { x.shape[0] } else { 1 }
}

fn last_dim(shape: &[usize]) -> anyhow::Result<usize> {
    shape
        .last()
        .copied()
        .ok_or_else(|| shape_err("shape", "empty shape"))
}

pub(super) fn parse_bth(t: &Tensor, what: &str) -> anyhow::Result<(usize, usize, usize)> {
    match t.shape.as_slice() {
        &[h, d] => Ok((1, h, d)),
        &[tok, h, d] => Ok((tok, h, d)),
        other => Err(shape_err(
            "shape",
            format!("{what}: expected [t,h,d] or [h,d], got {other:?}"),
        )),
    }
}

fn row_index(id: i32, n_vocab: usize) -> anyhow::Result<usize> {
    let i = usize::try_from(id).map_err(|_| CoreError::RowId { id, n: n_vocab })?;
    if i >= n_vocab {
        return Err(CoreError::RowId { id, n: n_vocab }.into());
    }
    Ok(i)
}

#[cfg(test)]
mod tests;
