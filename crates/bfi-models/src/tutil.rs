//! Host-tensor helpers.
//!
//! Assumed bfi-core layout (ticket 2921 / PRD §5.2):
//!   `Tensor { shape: Vec<usize>, dtype: DType, storage: Storage }`
//!   `DType::F32`
//!   `Storage::F32(Vec<f32>)`
//!   `Tensor::from_f32(shape, data)` and `t.reshape(shape)` if those exist;
//!   otherwise the public fields above.
//!
//! If bfi-core lands with a different layout, this is the only file to patch.

use anyhow::{bail, ensure};
use bfi_core::{reused, DType, Storage, Tensor};
use bfi_gguf::{lookup_type, TYPE_F32};

pub fn f32_tensor(shape: Vec<usize>, data: Vec<f32>) -> Tensor {
    debug_assert_eq!(
        shape.iter().copied().product::<usize>(),
        data.len(),
        "f32_tensor shape/len mismatch"
    );
    Tensor {
        shape,
        dtype: DType::F32,
        storage: Storage::F32(data),
    }
}

pub fn zeros_f32(shape: Vec<usize>) -> Tensor {
    let n: usize = shape.iter().copied().product();
    f32_tensor(shape, vec![0.0; n])
}

#[cfg(test)]
pub fn ones_f32(shape: Vec<usize>) -> Tensor {
    let n: usize = shape.iter().copied().product();
    f32_tensor(shape, vec![1.0; n])
}

pub fn shape_of(t: &Tensor) -> &[usize] {
    t.shape.as_slice()
}

pub fn as_f32(t: &Tensor) -> anyhow::Result<&[f32]> {
    match &t.storage {
        Storage::F32(v) => Ok(v.as_slice()),
        _ => bail!("expected F32 storage, dtype={:?}", t.dtype),
    }
}

pub fn reshape(mut t: Tensor, shape: Vec<usize>) -> anyhow::Result<Tensor> {
    let old: usize = t.shape.iter().copied().product();
    let new: usize = shape.iter().copied().product();
    ensure!(
        old == new,
        "cannot reshape {:?} ({} elems) -> {:?} ({} elems)",
        t.shape,
        old,
        shape,
        new
    );
    t.shape = shape;
    Ok(t)
}

/// GGUF dims are innermost-first (GGML `ne[0]`). Logical row-major is reversed.
pub fn logical_shape(dims: &[u64]) -> Vec<usize> {
    dims.iter().rev().map(|&d| d as usize).collect()
}

pub fn f32_from_le_bytes(bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
    f32_from_le_bytes_in(Vec::new(), bytes)
}

/// [`f32_from_le_bytes`] in the memory of `spare`, where that has room.
pub fn f32_from_le_bytes_in(spare: Vec<f32>, bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
    ensure!(
        bytes.len().is_multiple_of(4),
        "F32 tensor byte length {} is not a multiple of 4",
        bytes.len()
    );
    let mut values = reused(spare, bytes.len() / 4)?;
    bfi_gguf::dequant_tensor(bfi_gguf::require_type(TYPE_F32, "of f32 values")?, bytes, &mut values)?;
    Ok(values)
}

pub fn is_f32(ggml_type: u32) -> bool {
    ggml_type == TYPE_F32 || lookup_type(ggml_type).map(|t| t.id == TYPE_F32).unwrap_or(false)
}

/// Split `t` along the last dim into chunks of `sizes` (must sum to that dim).
pub fn split_last(t: &Tensor, sizes: &[usize]) -> anyhow::Result<Vec<Tensor>> {
    let s = shape_of(t);
    ensure!(!s.is_empty(), "split_last: empty shape");
    let last = *s.last().unwrap();
    let sum: usize = sizes.iter().copied().sum();
    ensure!(
        sum == last,
        "split_last sizes {sizes:?} sum {sum} != last dim {last}"
    );
    let rows: usize = if s.len() == 1 {
        1
    } else {
        s[..s.len() - 1].iter().copied().product()
    };
    let data = as_f32(t)?;
    let mut out = Vec::with_capacity(sizes.len());
    for (idx, &sz) in sizes.iter().enumerate() {
        let offset: usize = sizes[..idx].iter().copied().sum();
        let mut part = Vec::with_capacity(rows * sz);
        for r in 0..rows {
            let start = r * last + offset;
            part.extend_from_slice(&data[start..start + sz]);
        }
        let mut shape = s.to_vec();
        *shape.last_mut().unwrap() = sz;
        out.push(f32_tensor(shape, part));
    }
    Ok(out)
}

/// Split a `[t, n_vocab]` logits tensor into one [`crate::Logits`] per row.
/// One row (a decode step) moves the buffer, no copy.
pub fn logit_rows(t: Tensor, n_vocab: usize) -> anyhow::Result<Vec<crate::Logits>> {
    let data = match t.storage {
        Storage::F32(v) => v,
        _ => bail!("logits: expected F32 storage, dtype={:?}", t.dtype),
    };
    ensure!(
        n_vocab > 0 && !data.is_empty() && data.len() % n_vocab == 0,
        "logits len {} is not a whole number of n_vocab={n_vocab} rows",
        data.len()
    );
    if data.len() == n_vocab {
        return Ok(vec![crate::Logits { values: data }]);
    }
    Ok(data
        .chunks_exact(n_vocab)
        .map(|row| crate::Logits { values: row.to_vec() })
        .collect())
}

/// The last row of a `[t, d]` F32 tensor, as `[1, d]`.
pub(crate) fn last_row(x: &Tensor) -> anyhow::Result<Tensor> {
    let t = shape_of(x).first().copied().unwrap_or(0);
    ensure!(t > 0, "empty sequence");
    rows(x, t - 1..t)
}

/// Rows `range` of a `[t, d]` F32 tensor.
pub(crate) fn rows(x: &Tensor, range: std::ops::Range<usize>) -> anyhow::Result<Tensor> {
    let s = shape_of(x);
    ensure!(s.len() == 2, "expected [t, d], got {s:?}");
    ensure!(range.start <= range.end && range.end <= s[0], "rows {range:?} of {s:?}");
    let d = s[1];
    Ok(f32_tensor(vec![range.len(), d], as_f32(x)?[range.start * d..range.end * d].to_vec()))
}

/// The `[c, r]` transpose of a `[r, c]` F32 tensor.
pub(crate) fn transposed(x: &Tensor) -> anyhow::Result<Tensor> {
    let &[r, c] = shape_of(x) else {
        bail!("expected a matrix, got {:?}", x.shape);
    };
    let data = as_f32(x)?;
    let values = (0..c).flat_map(|j| (0..r).map(move |i| data[i * c + j])).collect();
    Ok(f32_tensor(vec![c, r], values))
}
