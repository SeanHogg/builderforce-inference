//! GGUF weights onto a backend and their shape checks: the one copy every
//! architecture's loader (`qwen3`, `qwen35`, the streaming `qwen3`) uses.

use anyhow::{anyhow, ensure, Context};
use bfi_core::{Backend, DType, Tensor};
use bfi_gguf::{GgufFile, ModelHeader};

use crate::tutil;

/// Tensor `name` of `file` onto `backend` ([`weight_from_bytes`]).
pub(crate) fn load_weight(file: &GgufFile, backend: &dyn Backend, name: &str) -> anyhow::Result<Tensor> {
    let info = file
        .tensor_info(name)
        .with_context(|| format!("missing tensor {name}"))?;
    weight_from_bytes(backend, name, info.ggml_type, &info.dims, file.tensor_bytes(name)?)
}

/// One GGUF tensor onto `backend`: F32 as is, a 1-D vector (a norm) widened to F32 (the
/// kernels read norms as F32), any other matrix uploaded PACKED (`Q1_0` stays 18 bytes
/// per 128 weights). Shared by the file loader and the streaming one.
pub(crate) fn weight_from_bytes(
    backend: &dyn Backend,
    name: &str,
    ggml_type: u32,
    dims: &[u64],
    bytes: &[u8],
) -> anyhow::Result<Tensor> {
    let shape = tutil::logical_shape(dims);
    if tutil::is_f32(ggml_type) {
        let data = tutil::f32_from_le_bytes(bytes)?;
        return backend.upload_f32(&shape, &data);
    }
    if dims.len() <= 1 {
        let ty = bfi_gguf::require_type(ggml_type, name)?;
        let n: usize = shape.iter().product();
        let mut data = vec![0.0f32; n];
        bfi_gguf::dequant_tensor(ty, bytes, &mut data).with_context(|| format!("dequant {name}"))?;
        return backend.upload_f32(&shape, &data);
    }
    let dtype = DType::from_ggml(ggml_type)
        .ok_or_else(|| anyhow!("unsupported ggml type {ggml_type} for tensor {name}"))?;
    backend.upload_quant(&shape, dtype, bytes)
}

/// `w` is a `[n_out, n_in]` matrix (any leading dims folded into `n_out`).
pub(crate) fn check_in_out(
    w: &Tensor,
    n_in: usize,
    n_out: usize,
    layer: usize,
    name: &str,
) -> anyhow::Result<()> {
    ensure!(
        w.shape.len() >= 2,
        "blk.{layer}.{name} expected rank >= 2, got {:?}",
        w.shape
    );
    let got_in = *w.shape.last().unwrap();
    let got_out = w.n_elems() / got_in;
    ensure!(
        got_in == n_in && got_out == n_out,
        "blk.{layer}.{name} shape {:?} (in={got_in} out={got_out}) != expected in={n_in} out={n_out}",
        w.shape
    );
    Ok(())
}

/// The last dimension of `t` (0 for a scalar).
pub(crate) fn last_dim(t: &Tensor) -> usize {
    t.shape.last().copied().unwrap_or(0)
}

/// `{arch}.{field}` as a usize, or an error naming the missing key.
pub(crate) fn arch_usize(h: &ModelHeader, arch: &str, field: &str) -> anyhow::Result<usize> {
    h.arch_u64(field)
        .map(|v| v as usize)
        .ok_or_else(|| anyhow!("missing GGUF metadata {arch}.{field}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_core::CpuBackend;
    use bfi_gguf::{lookup_type, synthetic_blocks, TYPE_Q8_0};

    #[test]
    fn regression_a_1d_quantized_tensor_is_widened_to_f32_for_every_loader() {
        // regression: qwen35 had its own `load_weight`, which uploaded a 1-D non-F32
        // tensor (a norm) packed although the kernels read norms as F32; qwen3 widened
        // it. Both loaders and the streaming one now share `weight_from_bytes`.
        let ty = lookup_type(TYPE_Q8_0).unwrap();
        let bytes = synthetic_blocks(TYPE_Q8_0, 2, 7).unwrap();
        let norm = weight_from_bytes(&CpuBackend, "blk.0.attn_norm.weight", TYPE_Q8_0, &[64], &bytes).unwrap();
        assert_eq!((norm.dtype, norm.shape.clone()), (DType::F32, vec![64]));
        let mut want = vec![0.0f32; 64];
        bfi_gguf::dequant_tensor(ty, &bytes, &mut want).unwrap();
        assert_eq!(norm.as_f32().unwrap(), &want[..]);
        let matrix = weight_from_bytes(&CpuBackend, "blk.0.attn_q.weight", TYPE_Q8_0, &[32, 2], &bytes).unwrap();
        assert_eq!((matrix.dtype, matrix.shape.clone()), (DType::Q8_0, vec![2, 32]), "a matrix stays packed");
    }
}
