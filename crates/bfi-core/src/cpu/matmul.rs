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

use anyhow::anyhow;
use bfi_gguf::{dequant_tensor, GgmlType};

use super::qmatmul::matmul_tiled;
use crate::{par, simd};

pub(super) fn matmul_f32(
    w: &[f32],
    x: &[f32],
    out: &mut [f32],
    n_out: usize,
    n_in: usize,
) {
    // A token's row per task; one token (a weight the gemv cannot take, e.g. not whole
    // blocks) is split into row chunks instead, so it is not single-threaded.
    let chunk = if out.len() == n_out { par::task_len(n_out, MIN_CHUNK_ROWS) } else { n_out };
    par::for_each_chunk_indexed(out, chunk, |c, part| {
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
    par::for_each_chunk_indexed(&mut cols, n_tokens, |o, col| {
        let w = row(o);
        for (t, c) in col.iter_mut().enumerate() {
            *c = kernel.dot(w, &x[t * n_in..(t + 1) * n_in]);
        }
    });
    transpose_into(&cols, out, n_tokens, n_out);
    Ok(())
}

/// `out[t][o] = cols[o][t]`, token rows in parallel.
pub(super) fn transpose_into(cols: &[f32], out: &mut [f32], n_tokens: usize, n_out: usize) {
    par::for_each_chunk_indexed(out, n_out, |t, row| {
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
mod tests {
    use crate::simd::act::effective_activations;
    use crate::{Backend, CpuBackend, DType, Tensor};
    use bfi_gguf::{
        lookup_type, synthetic_blocks, synthetic_floats, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0,
    };

    fn quant(dtype: DType, n_out: usize, n_in: usize, seed: u32) -> Tensor {
        let ty = lookup_type(dtype.ggml_id()).unwrap();
        let bytes = synthetic_blocks(ty.id, n_out * n_in / ty.block_elems, seed).unwrap();
        CpuBackend
            .upload_quant(&[n_out, n_in], dtype, &bytes)
            .unwrap()
    }

    #[test]
    fn regression_quant_matmul_matches_the_dequantized_f32_matmul() {
        // regression: K-quant rows were dequantized into a fresh n_in Vec per row per
        // token; the fused / SIMD row kernels must still compute the same product. On
        // the integer path that product is over the 8-bit activations the kernels see.
        for (dtype, id) in [
            (DType::Q4_K, TYPE_Q4_K),
            (DType::Q6_K, TYPE_Q6_K),
            (DType::Q8_0, TYPE_Q8_0),
        ] {
            let (n_out, n_in) = (24, 512);
            let w = quant(dtype, n_out, n_in, id);
            let wf = CpuBackend.dequant(&w).unwrap();
            for n_tokens in [1, 5] {
                let xv = synthetic_floats(n_tokens * n_in, 9);
                let x_seen = effective_activations(id, &xv, n_in);
                let x = Tensor::f32(vec![n_tokens, n_in], xv);
                let got = CpuBackend.matmul_q(&w, &x).unwrap();
                let want = CpuBackend
                    .matmul_q(&wf, &Tensor::f32(vec![n_tokens, n_in], x_seen))
                    .unwrap();
                assert_eq!(got.shape, vec![n_tokens, n_out]);
                for (g, r) in got.as_f32().unwrap().iter().zip(want.as_f32().unwrap()) {
                    assert!(
                        (g - r).abs() <= 1e-4 * r.abs().max(1.0),
                        "{dtype:?} t={n_tokens}: {g} vs {r}"
                    );
                }
            }
        }
    }

    #[test]
    fn prefill_rows_equal_decode_rows_bit_for_bit() {
        for dtype in [
            DType::Q4_K,
            DType::Q5_K,
            DType::Q6_K,
            DType::Q8_0,
            DType::Q1_0,
            DType::PQ2_0,
        ] {
            let (n_out, n_in, n_tokens) = (9, 512, 4);
            let w = quant(dtype, n_out, n_in, 3);
            let xs = synthetic_floats(n_tokens * n_in, 4);
            let all = CpuBackend
                .matmul_q(&w, &Tensor::f32(vec![n_tokens, n_in], xs.clone()))
                .unwrap();
            for t in 0..n_tokens {
                let one = Tensor::f32(vec![1, n_in], xs[t * n_in..(t + 1) * n_in].to_vec());
                let dec = CpuBackend.matmul_q(&w, &one).unwrap();
                let row = &all.as_f32().unwrap()[t * n_out..(t + 1) * n_out];
                let same = row
                    .iter()
                    .zip(dec.as_f32().unwrap())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{dtype:?} token {t}: prefill row differs from decode");
            }
        }
    }

    #[test]
    fn regression_tiled_prefill_equals_single_token_decodes_bit_for_bit() {
        // regression: prefill now quantizes the activations once and runs multi-token
        // tiles (with narrower tail tiles and more than one row task); every token's
        // row must still equal its own 1-token decode, bit for bit, at any count.
        for dtype in [DType::Q4_K, DType::Q6_K, DType::Q8_0, DType::Q1_0] {
            let (n_out, n_in) = (37, 512);
            let w = quant(dtype, n_out, n_in, 11);
            for n_tokens in [2, 3, 4, 5, 8, 9, 13, 17, 67, 99] {
                let xs = synthetic_floats(n_tokens * n_in, 12 + n_tokens as u32);
                let all = CpuBackend
                    .matmul_q(&w, &Tensor::f32(vec![n_tokens, n_in], xs.clone()))
                    .unwrap();
                for t in 0..n_tokens {
                    let one = Tensor::f32(vec![1, n_in], xs[t * n_in..(t + 1) * n_in].to_vec());
                    let dec = CpuBackend.matmul_q(&w, &one).unwrap();
                    let row = &all.as_f32().unwrap()[t * n_out..(t + 1) * n_out];
                    for (o, (a, b)) in row.iter().zip(dec.as_f32().unwrap()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{dtype:?} n={n_tokens} token {t} row {o}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn regression_f16_weights_keep_the_whole_row_dequant_bits() {
        // regression: F16/BF16 rows (no vec_dot) were "dequantize the whole row, then one
        // dot"; the fallback must keep those exact bits (wasm numerics depend on it), so
        // it equals the f32 matmul over the dequantized weights bit for bit.
        let (n_out, n_in) = (3, 600);
        let wf = synthetic_floats(n_out * n_in, 5);
        let bytes: Vec<u8> = wf
            .iter()
            .flat_map(|&v| bfi_gguf::f32_to_f16(v).to_le_bytes())
            .collect();
        let w = CpuBackend
            .upload_quant(&[n_out, n_in], DType::F16, &bytes)
            .unwrap();
        let x = Tensor::f32(vec![1, n_in], synthetic_floats(n_in, 6));
        let got = CpuBackend.matmul_q(&w, &x).unwrap();
        let want = CpuBackend
            .matmul_q(&CpuBackend.dequant(&w).unwrap(), &x)
            .unwrap();
        for (g, r) in got.as_f32().unwrap().iter().zip(want.as_f32().unwrap()) {
            assert_eq!(g.to_bits(), r.to_bits(), "{g} vs {r}");
        }
    }

    #[test]
    fn regression_a_one_token_f32_matmul_splits_its_rows_and_keeps_the_bits() {
        // regression: `matmul_f32` split work by token only, so one token (a weight the
        // gemv cannot take) ran on one thread. Row chunks must give the same bits.
        let (n_out, n_in) = (300, 64);
        let w = synthetic_floats(n_out * n_in, 1);
        let x = synthetic_floats(n_in, 2);
        let mut par_out = vec![0.0f32; n_out];
        super::matmul_f32(&w, &x, &mut par_out, n_out, n_in);
        let mut seq_out = vec![0.0f32; n_out];
        crate::with_sequential(|| super::matmul_f32(&w, &x, &mut seq_out, n_out, n_in));
        for (o, (a, b)) in par_out.iter().zip(&seq_out).enumerate() {
            let want = crate::simd::dot_f32(&w[o * n_in..(o + 1) * n_in], &x);
            assert_eq!(a.to_bits(), want.to_bits(), "row {o}");
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
