//! `CpuBackend::matmul_q`: f32 or packed-quant weights `[n_out, n_in]` against f32
//! activations `[n_tokens, n_in]`.
//!
//! Each packed row runs ONE row kernel, chosen once per matmul: the active SIMD level's
//! kernel for the type when it has one (`simd::row_dot`), else the registry's per-block
//! `vec_dot`, else a whole-row dequant into reused per-thread scratch. No per-row
//! allocation.
//! Every output element is computed by the same code whatever thread runs it, so
//! results are bit-identical at any thread count; prefill (`n_tokens > 1`) runs the
//! same row kernel per token as decode, so a token's logits do not depend on batching.

use anyhow::anyhow;
use bfi_gguf::{dequant_tensor, GgmlType};

use crate::{par, simd};

pub(super) fn matmul_f32(
    w: &[f32],
    x: &[f32],
    out: &mut [f32],
    n_tokens: usize,
    n_out: usize,
    n_in: usize,
) {
    if n_tokens <= 1 {
        let xrow = x;
        par::for_each_indexed(out, |o, dst| {
            let wr = &w[o * n_in..(o + 1) * n_in];
            *dst = simd::dot_f32(wr, xrow);
        });
        return;
    }
    par::for_each_chunk_indexed(out, n_out, |t, row| {
        let xr = &x[t * n_in..(t + 1) * n_in];
        for o in 0..n_out {
            let wr = &w[o * n_in..(o + 1) * n_in];
            row[o] = simd::dot_f32(wr, xr);
        }
    });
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
        matmul_f32(&w, x, out, n_tokens, n_out, n_in);
        return Ok(());
    }
    let row_bytes = n_in / ty.block_elems * ty.block_bytes;
    let kernel = RowKernel::new(ty);
    let row = |o: usize| &bytes[o * row_bytes..(o + 1) * row_bytes];
    if n_tokens <= 1 {
        par::for_each_indexed(out, |o, dst| *dst = kernel.dot(row(o), x));
        return Ok(());
    }
    // Prefill: each weight row stays in cache while it meets every token. `cols` is the
    // output transposed (`[n_out][n_tokens]`): one allocation for the whole matmul.
    let mut cols = vec![0.0f32; n_out * n_tokens];
    par::for_each_chunk_indexed(&mut cols, n_tokens, |o, col| {
        let w = row(o);
        for (t, c) in col.iter_mut().enumerate() {
            *c = kernel.dot(w, &x[t * n_in..(t + 1) * n_in]);
        }
    });
    for (o, col) in cols.chunks_exact(n_tokens).enumerate() {
        for (t, &v) in col.iter().enumerate() {
            out[t * n_out + o] = v;
        }
    }
    Ok(())
}

/// One packed row · `x`, resolved once per matmul.
#[derive(Clone, Copy)]
struct RowKernel {
    ty: &'static GgmlType,
    simd: Option<simd::RowDot>,
}

impl RowKernel {
    fn new(ty: &'static GgmlType) -> Self {
        Self {
            ty,
            simd: simd::row_dot(ty.id),
        }
    }

    #[inline]
    fn dot(&self, row: &[u8], x: &[f32]) -> f32 {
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
        // token; the fused / SIMD row kernels must still compute the same product.
        for (dtype, id) in [
            (DType::Q4_K, TYPE_Q4_K),
            (DType::Q6_K, TYPE_Q6_K),
            (DType::Q8_0, TYPE_Q8_0),
        ] {
            let (n_out, n_in) = (24, 512);
            let w = quant(dtype, n_out, n_in, id);
            let wf = CpuBackend.dequant(&w).unwrap();
            for n_tokens in [1, 5] {
                let x = Tensor::f32(vec![n_tokens, n_in], synthetic_floats(n_tokens * n_in, 9));
                let got = CpuBackend.matmul_q(&w, &x).unwrap();
                let want = CpuBackend.matmul_q(&wf, &x).unwrap();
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
}
