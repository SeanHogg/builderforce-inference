//! `CpuBackend::matmul_q` over more than one token (one token runs the decode GEMV,
//! `super::gemv`, on the same row kernels): f32 or packed-quant weights `[n_out, n_in]` against f32
//! activations `[n_tokens, n_in]`.
//!
//! A packed type the active SIMD level tiles (`simd::quant_dot`: `Q4_K`, `Q6_K`,
//! `Q8_0`, `Q1_0` on AVX2 / NEON) runs the integer path (`super::qmatmul`): each
//! token's activation row is quantized ONCE per matmul (`Q8_K` / `Q8_0`), then every
//! weight block is unpacked once per tile of tokens (or, for `Q8_0` / `Q1_0` prefill,
//! once per repacked 8-row group).
//! Any other type runs ONE f32 row kernel per (row, token), chosen once per matmul: the
//! level's kernel for the type (`simd::row_dot`), else the registry's per-block
//! `vec_dot`, else a whole-row dequant into reused per-thread scratch. No per-row
//! allocation on either path.
//!
//! Every output element is computed by the same code whatever thread runs it, so
//! results are bit-identical at any thread count. A token's logits do not depend on
//! batching either: its activations quantize the same alone or in a batch, and the
//! tiles (any width) and group kernels run the same per-(row, token) float operations,
//! so prefill (`n_tokens > 1`) and decode produce the same bits for the same token.

use anyhow::{anyhow, ensure};
use bfi_gguf::{dequant_tensor, GgmlType};

use super::gemv::Epilogue;
use super::ggml_ty;
use super::qmatmul::{matmul_tiled, matmul_tiled_fused, Weight};
use super::weight_rows::WeightRows;
use crate::interleaved::Interleaved;
use crate::simd::act::{ActBlock, BlockQ8K, BlockQ8_0};
use crate::simd::QuantTile;
use crate::tensor::{matmul_dims, Storage, Tensor};
use crate::{par, scratch, simd};

/// The values in one 8-bit block of the activations that a product over several tokens makes for
/// weights of this type with rows of `n_in`; `None` for weights without an integer kernel
/// here. With one, products are written straight into the result, and weights that read the same
/// blocks run as one region (`matmul_fused`). Without one, a packed weight's products are made
/// in a buffer of the result's size first, and fused ops are composed of single ones.
pub fn activation_block(ggml_id: u32, n_in: usize) -> Option<usize> {
    let q = simd::quant_dot(ggml_id)?;
    let whole = ggml_ty(ggml_id).is_ok_and(|ty| n_in.is_multiple_of(ty.block_elems));
    whole.then_some(match q.tile {
        QuantTile::Q8K(..) => BlockQ8K::ELEMS,
        QuantTile::Q8_0(..) => BlockQ8_0::ELEMS,
    })
}

pub(super) fn matmul_f32(
    w: &[f32],
    x: &[f32],
    out: &mut [f32],
    n_out: usize,
    n_in: usize,
) {
    let chunk = f32_chunk(n_out, out.len(), par::current_threads());
    let n_tokens = out.len() / n_out.max(1);
    par::for_each_chunk_indexed(par::Pool::for_tokens(n_tokens), out, chunk, |c, part| {
        let (t, o0) = (c * chunk / n_out.max(1), c * chunk % n_out.max(1));
        let xr = &x[t * n_in..(t + 1) * n_in];
        for (j, v) in part.iter_mut().enumerate() {
            let o = o0 + j;
            *v = simd::dot_f32(&w[o * n_in..(o + 1) * n_in], xr);
        }
    });
}

/// Fewest output rows of a one-token [`matmul_f32`] task.
const MIN_CHUNK_ROWS: usize = 16;

/// Outputs per [`matmul_f32`] task over `threads`: a token's row each, but one token
/// (a weight the gemv cannot take, e.g. not whole blocks) is split into row chunks, so
/// it is not single-threaded.
fn f32_chunk(n_out: usize, n_outputs: usize, threads: usize) -> usize {
    if n_outputs == n_out {
        par::task_len_for(n_out, MIN_CHUNK_ROWS, threads)
    } else {
        n_out
    }
}

pub(super) fn matmul_quant(
    ty: &'static GgmlType,
    bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    n_tokens: usize,
    n_out: usize,
    n_in: usize,
) -> anyhow::Result<()> {
    if !n_in.is_multiple_of(ty.block_elems) {
        let mut w = vec![0.0f32; n_out * n_in];
        dequant_tensor(ty, bytes, &mut w).map_err(|e| anyhow!("{e}"))?;
        matmul_f32(&w, x, out, n_out, n_in);
        return Ok(());
    }
    let row_bytes = n_in / ty.block_elems * ty.block_bytes;
    if let Some(q) = simd::quant_dot(ty.id) {
        matmul_tiled(q, bytes, x, out, (n_tokens, n_out, n_in, row_bytes));
        return Ok(());
    }
    let kernel = RowKernel::new(ty);
    let row = |o: usize| &bytes[o * row_bytes..(o + 1) * row_bytes];
    // Prefill: each weight row stays in cache while it meets every token. `cols` is the
    // output transposed (`[n_out][n_tokens]`): one allocation for the whole matmul.
    let mut cols = vec![0.0f32; n_out * n_tokens];
    par::for_each_chunk_indexed(par::Pool::for_tokens(n_tokens), &mut cols, n_tokens, |o, col| {
        let w = row(o);
        for (t, c) in col.iter_mut().enumerate() {
            *c = kernel.dot(w, &x[t * n_in..(t + 1) * n_in]);
        }
    });
    transpose_into(&cols, out, n_tokens, n_out);
    Ok(())
}

/// `out = x · Wᵀ` over an interleaved weight.
pub(super) fn matmul_interleaved(w: &Interleaved, x: &[f32], out: &mut [f32], dims: (usize, usize, usize)) -> anyhow::Result<()> {
    let ran = matmul_tiled_fused(&[interleaved_weight(w)?], x, out, dims, Epilogue::Store);
    ensure!(ran, "one weight reads one activation format");
    Ok(())
}

fn interleaved_weight(w: &Interleaved) -> anyhow::Result<Weight<'_>> {
    let id = w.kernel().layout.type_id;
    let q = simd::quant_dot(id).ok_or_else(|| anyhow!("interleaved type {id} has no integer kernel"))?;
    Ok(Weight { q, rows: WeightRows::Interleaved(w) })
}

/// `Backend::matmul_swiglu` (`ws = [gate, up]`) or `matmul_add` (`ws = [w]`) over more
/// than one token as ONE tiled region with the epilogue applied in place
/// ([`matmul_tiled_fused`]); `None` when a weight is not on the tiled path (F32, a
/// type with no integer kernel, rows that are not whole blocks, gate and up reading
/// different activation formats) or the shapes disagree; the caller then composes.
pub(super) fn matmul_fused(ws: &[&Tensor], x: &Tensor, epilogue: Epilogue<'_>) -> anyhow::Result<Option<Vec<f32>>> {
    matmul_fused_in(Vec::new(), ws, x, epilogue)
}

/// [`matmul_fused`] into the memory of `spare` when it is large enough.
pub(super) fn matmul_fused_in(spare: Vec<f32>, ws: &[&Tensor], x: &Tensor, epilogue: Epilogue<'_>) -> anyhow::Result<Option<Vec<f32>>> {
    let x_f = x.as_f32()?;
    let mut dims = None;
    let mut weights = Vec::with_capacity(ws.len());
    for w in ws {
        let d = matmul_dims(w, x)?;
        if dims.is_some_and(|e| e != d) {
            return Ok(None);
        }
        dims = Some(d);
        let (ggml_id, bytes) = match &w.storage {
            Storage::F32(_) => return Ok(None),
            Storage::Interleaved(w) => {
                weights.push(interleaved_weight(w)?);
                continue;
            }
            Storage::Quant { ggml_id, bytes, .. } => (ggml_id, bytes),
        };
        let ty = ggml_ty(*ggml_id)?;
        let Some(q) = simd::quant_dot(ty.id).filter(|_| d.2.is_multiple_of(ty.block_elems)) else { return Ok(None) };
        weights.push(Weight { q, rows: WeightRows::Gguf(bytes, d.2 / ty.block_elems * ty.block_bytes) });
    }
    let Some((n_tokens, n_out, n_in)) = dims else { return Ok(None) };
    if let Epilogue::Add(residual) = epilogue {
        if residual.len() != n_tokens * n_out {
            return Ok(None);
        }
    }
    // Every task writes its rows of every token, whatever the buffer held.
    let mut out = scratch::reused(spare, n_tokens * n_out)?;
    Ok(matmul_tiled_fused(&weights, x_f, &mut out, (n_tokens, n_out, n_in), epilogue).then_some(out))
}

/// `out[t][o] = cols[o][t]`, token rows in parallel on the step's pool.
pub(super) fn transpose_into(cols: &[f32], out: &mut [f32], n_tokens: usize, n_out: usize) {
    par::for_each_chunk_indexed(par::Pool::for_tokens(n_tokens), out, n_out, |t, row| {
        for (o, v) in row.iter_mut().enumerate() {
            *v = cols[o * n_tokens + t];
        }
    });
}

/// One packed row · `x`, resolved once per matmul.
#[derive(Clone, Copy)]
pub(super) struct RowKernel {
    ty: &'static GgmlType,
    simd: Option<simd::RowDot>,
}

impl RowKernel {
    pub(super) fn new(ty: &'static GgmlType) -> Self {
        Self {
            ty,
            simd: simd::row_dot(ty.id),
        }
    }

    #[inline]
    pub(super) fn dot(&self, row: &[u8], x: &[f32]) -> f32 {
        match self.simd {
            Some(f) => f(row, x),
            None => dot_blocks(self.ty, row, x),
        }
    }

    /// The type when [`RowKernel::dot`] is "dequantize the whole row, then
    /// `dot_f32(row, x)`" ([`simd::dequant_dot`]: F16 / BF16, no SIMD or `vec_dot`
    /// kernel): a caller dotting one row with several `x` may dequantize it once.
    pub(super) fn whole_row_dequant(&self) -> Option<&'static GgmlType> {
        (self.simd.is_none() && self.ty.vec_dot.is_none()).then_some(self.ty)
    }
}

/// A row with no SIMD kernel: the registry `vec_dot` block by block, else (F16 / BF16)
/// the whole-row dequant into per-thread scratch and one dot ([`simd::dequant_dot`],
/// the pre-port bits).
fn dot_blocks(ty: &GgmlType, row: &[u8], x: &[f32]) -> f32 {
    let (be, bb) = (ty.block_elems, ty.block_bytes);
    match ty.vec_dot {
        Some(vd) => row
            .chunks_exact(bb)
            .enumerate()
            .map(|(b, blk)| vd(blk, &x[b * be..(b + 1) * be]))
            .fold(0.0f32, |s, v| s + v),
        None => simd::dequant_dot(ty, row, x),
    }
}

#[cfg(test)]
#[path = "matmul_tests.rs"]
mod tests;
