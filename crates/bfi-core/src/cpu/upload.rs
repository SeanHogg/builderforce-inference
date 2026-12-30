//! A packed weight into the CPU's memory: in groups where that pays and there is a layout for it,
//! in its GGUF rows elsewhere.

use std::borrow::Cow;
use std::sync::Arc;

use anyhow::bail;

use super::{nbytes, shape_err};
use crate::interleaved::Interleaved;
use crate::tensor::{Pin, Storage, Tensor};
use crate::zeroed::copied;
use crate::DType;

/// Validate before either reordering matrix rows or retaining their GGUF storage. A `table`
/// keeps its rows ([`crate::Backend::upload_table`]).
pub(super) fn upload_packed(shape: &[usize], dtype: DType, bytes: Cow<'_, [u8]>, table: bool) -> anyhow::Result<Tensor> {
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

#[cfg(test)]
#[path = "upload_tests.rs"]
mod tests;
