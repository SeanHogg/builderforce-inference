use std::borrow::Cow;
use std::sync::Arc;

use crate::backend::{Backend, GatedDeltaParams, KeyWindow, RopeParams};
use crate::error::CoreError;
use crate::interleaved::Interleaved;
use crate::tensor::{n_elems_of, Pin, Storage, Tensor};
use crate::DType;
use anyhow::{anyhow, bail, Context};
use bfi_gguf::{dequant_tensor, lookup_type, GgmlType};
use crate::zeroed::{copied, zeroed_vec};
use crate::{compose, par, scratch};
use elementwise::{binary, sigmoid_f, silu_f, softmax_row, softplus_f, swiglu_into, unary};

mod attention;
mod attention_blocks;
mod attention_dequant;
mod attention_panels;
mod attention_plan;
mod attention_prefetch;
mod elementwise;
mod decode_pick;
mod gemv;
mod gemv_kernel;
pub use attention_dequant::unpacked_kv_bytes;
pub use decode_pick::decode_step_report;
pub use gemv::row_gemv;
pub use matmul::activation_block;
mod hadamard;
mod kv;
mod matmul;
#[cfg(test)]
mod prefill_sizes_tests;
mod qmatmul;
mod qmatmul_wide;
mod recurrent;
mod rope;
#[cfg(test)]
mod step_pool_tests;
mod weight_rows;
mod rope_angles;

use crate::tensor::matmul_dims;
use matmul::{matmul_f32, matmul_fused, matmul_fused_in, matmul_interleaved, matmul_quant};

/// Fewest elements a `swiglu` task covers: a decode step's row stays one inline task.
const SWIGLU_TASK_ELEMS: usize = 1 << 13;

pub struct CpuBackend;

/// Validate before either reordering matrix rows or retaining their GGUF storage.
fn upload_packed(shape: &[usize], dtype: DType, bytes: Cow<'_, [u8]>, table: bool) -> anyhow::Result<Tensor> {
    if dtype == DType::F32 {
        bail!("upload_quant: use upload_f32 for F32");
    }
    let n = nbytes(shape, dtype)?;
    if bytes.len() != n {
        return Err(shape_err("upload_quant", format!("bytes {} != expected {n}", bytes.len())));
    }
    if let (false, &[n_out, n_in]) = (table, shape) {
        if let Some(w) = Interleaved::for_weight(dtype.ggml_id(), &bytes, n_out, n_in)? {
            return Ok(Tensor { shape: shape.to_vec(), dtype, storage: Storage::Interleaved(Arc::new(w)) });
        }
    }
    // TensorStream reserves the exact tensor size. Never retain a larger backing
    // buffer for a small tensor. File slices and oversized buffers need a fallible copy.
    let resident = match bytes {
        Cow::Owned(v) if v.capacity() == n => v,
        other => copied(&other)?,
    };
    let pin = Pin::new(bfi_gguf::lock_if_requested(&resident));
    Ok(Tensor {
        shape: shape.to_vec(),
        dtype,
        storage: Storage::Quant { ggml_id: dtype.ggml_id(), pin, bytes: resident },
    })
}

impl Backend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn alloc(&self, shape: &[usize], dtype: DType) -> anyhow::Result<Tensor> {
        let n = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        let n = n.ok_or_else(|| shape_err("alloc", format!("{shape:?} does not fit the address space")))?;
        if dtype == DType::F32 {
            return Ok(Tensor::f32(shape.to_vec(), zeroed_vec(n)?));
        }
        let n = nbytes(shape, dtype)?;
        Ok(Tensor {
            shape: shape.to_vec(),
            dtype,
            storage: Storage::Quant {
                ggml_id: dtype.ggml_id(),
                pin: Pin::NONE,
                bytes: zeroed_vec(n)?,
            },
        })
    }

    fn upload_f32(&self, shape: &[usize], data: &[f32]) -> anyhow::Result<Tensor> {
        self.upload_f32_vec(shape, data.to_vec())
    }

    fn upload_f32_vec(&self, shape: &[usize], data: Vec<f32>) -> anyhow::Result<Tensor> {
        let n = n_elems_of(shape);
        if data.len() != n {
            return Err(shape_err(
                "upload_f32",
                format!("data len {} != n_elems {n}", data.len()),
            ));
        }
        Ok(Tensor::f32(shape.to_vec(), data))
    }

    fn upload_quant(&self, shape: &[usize], dtype: DType, bytes: &[u8]) -> anyhow::Result<Tensor> {
        upload_packed(shape, dtype, bytes.into(), false)
    }

    fn upload_table(&self, shape: &[usize], dtype: DType, bytes: &[u8]) -> anyhow::Result<Tensor> {
        upload_packed(shape, dtype, bytes.into(), true)
    }

    fn upload_quant_vec(&self, shape: &[usize], dtype: DType, bytes: Vec<u8>) -> anyhow::Result<Tensor> {
        upload_packed(shape, dtype, bytes.into(), false)
    }

    fn upload_table_vec(&self, shape: &[usize], dtype: DType, bytes: Vec<u8>) -> anyhow::Result<Tensor> {
        upload_packed(shape, dtype, bytes.into(), true)
    }

    fn dequant(&self, t: &Tensor) -> anyhow::Result<Tensor> {
        match &t.storage {
            Storage::F32(v) => Ok(Tensor::f32(t.shape.clone(), v.clone())),
            Storage::Quant { .. } | Storage::Interleaved(_) => {
                let ty = ggml_ty(t.dtype.ggml_id())?;
                let mut out = vec![0.0f32; t.n_elems()];
                dequant_tensor(ty, &t.packed_bytes()?, &mut out).map_err(|e| anyhow!("{e}"))?;
                Ok(Tensor::f32(t.shape.clone(), out))
            }
        }
    }

    fn matmul_q(&self, weights: &Tensor, x: &Tensor) -> anyhow::Result<Tensor> {
        self.matmul_q_in(Vec::new(), weights, x)
    }

    fn matmul_q_in(&self, spare: Vec<f32>, weights: &Tensor, x: &Tensor) -> anyhow::Result<Tensor> {
        let x_f = x.as_f32().context("matmul_q x")?;
        let (n_tokens, n_out, n_in) = matmul_dims(weights, x)?;
        // One token: the decode GEMV (`gemv`), the same row kernels in one team region.
        if let Some(mut outs) = gemv::matmul_many(&[weights], x)? {
            return outs.pop().context("matmul_q: gemv output");
        }
        // Each path below writes every value, whatever the buffer held.
        let mut out = scratch::reused(spare, n_tokens * n_out)?;
        match &weights.storage {
            Storage::F32(w) => matmul_f32(w, x_f, &mut out, n_out, n_in),
            Storage::Interleaved(w) => matmul_interleaved(w, x_f, &mut out, (n_tokens, n_out, n_in))?,
            Storage::Quant { ggml_id, bytes, .. } => {
                let ty = ggml_ty(*ggml_id)?;
                matmul_quant(ty, bytes, x_f, &mut out, n_tokens, n_out, n_in)?;
            }
        }
        Ok(Tensor::f32(vec![n_tokens, n_out], out))
    }

    fn rms_norm(&self, x: &Tensor, weight: &Tensor, eps: f32) -> anyhow::Result<Tensor> {
        elementwise::rms_norm(x, weight, eps)
    }

    fn rope(&self, x: &mut Tensor, pos: &[i32], params: &RopeParams) -> anyhow::Result<()> {
        rope::rope_impl(x, pos, params)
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
        unary(x, silu_f)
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
        let mut out = g.to_vec();
        let chunk = par::task_len(out.len(), SWIGLU_TASK_ELEMS);
        par::for_each_chunk_indexed(par::Pool::for_tokens(tokens(gate)), &mut out, chunk, |c, part| {
            swiglu_into(part, &u[c * chunk..c * chunk + part.len()]);
        });
        Ok(Tensor::f32(gate.shape.clone(), out))
    }

    fn sigmoid(&self, x: &Tensor) -> anyhow::Result<Tensor> {
        unary(x, sigmoid_f)
    }

    fn softplus(&self, x: &Tensor) -> anyhow::Result<Tensor> {
        unary(x, softplus_f)
    }

    fn l2_norm(&self, x: &Tensor, eps: f32) -> anyhow::Result<Tensor> {
        elementwise::l2_norm(x, eps)
    }

    fn conv1d_causal(&self, x: Tensor, kernel: &Tensor, history: &mut Option<Tensor>) -> anyhow::Result<Tensor> {
        recurrent::conv1d_causal(x, kernel, history)
    }

    fn hadamard(&self, x: &mut Tensor, block: usize, signs: Option<&[f32]>, inverse: bool) -> anyhow::Result<()> {
        hadamard::hadamard(x, block, signs, inverse)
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
            Storage::Quant { .. } | Storage::Interleaved(_) => {
                let ty = ggml_ty(weight.dtype.ggml_id())?;
                // Rows of the last dimension per id (one, for a matrix).
                let per = n_embd / last_dim(&weight.shape)?.max(1);
                for (r, &id) in ids.iter().enumerate() {
                    let i = row_index(id, n_vocab)?;
                    dequant_tensor(ty, &weight.packed_rows(i * per..(i + 1) * per)?, &mut out[r * n_embd..(r + 1) * n_embd])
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
        Ok(self.matmul_swiglu_in(Vec::new(), gate, up, x)?.0)
    }

    fn matmul_swiglu_in(&self, spare: Vec<f32>, gate: &Tensor, up: &Tensor, x: &Tensor) -> anyhow::Result<(Tensor, bool)> {
        match gemv::matmul_swiglu(gate, up, x)? {
            Some(out) => Ok((out, false)),
            None => match matmul_fused_in(spare, &[gate, up], x, gemv::Epilogue::SwiGlu)? {
                Some(out) => {
                    let (n_tokens, n_out, _) = matmul_dims(gate, x)?;
                    Ok((Tensor::f32(vec![n_tokens, n_out], out), true))
                }
                None => Ok((compose::matmul_swiglu(self, gate, up, x)?, false)),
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

    fn attention_cached_window(&self, q: &Tensor, k: &Tensor, v: &Tensor, n_kv: usize, window: KeyWindow) -> anyhow::Result<Option<Tensor>> {
        kv::attention_windowed(q, k, v, n_kv, Some(window)).map(Some)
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
    let bytes = ty
        .bytes_for_elems(n)
        .ok_or_else(|| anyhow!("n_elems {n} is not a multiple of {} block {}", ty.name, ty.block_elems))?;
    usize::try_from(bytes).with_context(|| format!("{bytes} bytes do not fit the address space"))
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
