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
use bfi_core::{DType, Storage, Tensor};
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
    ensure!(
        bytes.len().is_multiple_of(4),
        "F32 tensor byte length {} is not a multiple of 4",
        bytes.len()
    );
    Ok(bfi_gguf::f32s_from_le(bytes))
}

pub fn is_f32(ggml_type: u32) -> bool {
    ggml_type == TYPE_F32 || lookup_type(ggml_type).map(|t| t.id == TYPE_F32).unwrap_or(false)
}

/// Concatenate F32 tensors along the last dimension, in one pass.
pub fn concat_last(parts: &[Tensor]) -> anyhow::Result<Tensor> {
    let mut lead: Option<&[usize]> = None;
    let mut srcs = Vec::with_capacity(parts.len());
    for t in parts {
        let Some((&dim, dims)) = shape_of(t).split_last() else { bail!("concat_last: empty shape") };
        ensure!(*lead.get_or_insert(dims) == dims, "concat_last leading dims {lead:?} vs {dims:?}");
        srcs.push((as_f32(t)?, dim));
    }
    let Some(lead) = lead else { bail!("concat_last: no tensors") };
    let rows: usize = lead.iter().product();
    let last: usize = srcs.iter().map(|s| s.1).sum();
    let mut out = Vec::with_capacity(rows * last);
    for r in 0..rows {
        for (data, dim) in &srcs {
            out.extend_from_slice(&data[r * dim..(r + 1) * dim]);
        }
    }
    let mut shape = lead.to_vec();
    shape.push(last);
    Ok(f32_tensor(shape, out))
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

/// The rows of `a` (`[t, d]`, F32), then those of `b`.
pub(crate) fn concat_rows(a: &Tensor, b: &Tensor) -> anyhow::Result<Tensor> {
    let (sa, sb) = (shape_of(a), shape_of(b));
    ensure!(sa.len() == 2 && sb.len() == 2 && sa[1] == sb[1], "concat_rows {sa:?} and {sb:?}");
    Ok(f32_tensor(vec![sa[0] + sb[0], sa[1]], [as_f32(a)?, as_f32(b)?].concat()))
}
