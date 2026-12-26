//! [`Kept`]: the used rows of one K or V tensor, sliced out of its full-context capacity.

use anyhow::{bail, Context};
use bfi_core::{Backend, CpuBackend, DType, Storage, Tensor};

use crate::kv_cache;

/// One K or V layer, kept as its used rows when the storage allows it.
pub(super) enum Kept {
    Rows { shape: Vec<usize>, used: Vec<f32> },
    /// The used rows of a packed KV cache (f16, q8_0: `BFI_KV_TYPE`). Each (position,
    /// head) row is packed on its own, so the first `n` positions are a prefix of bytes.
    Packed { shape: [usize; 3], dtype: DType, used: Vec<u8> },
    Whole(Tensor),
}

impl Kept {
    pub(super) fn bytes(&self) -> usize {
        match self {
            Kept::Rows { used, .. } => used.len() * 4,
            Kept::Packed { used, .. } => used.len(),
            Kept::Whole(t) => tensor_bytes(t),
        }
    }

    /// Elements per token row (everything but the leading dimension).
    pub(super) fn row_len(shape: &[usize]) -> usize {
        shape.iter().skip(1).product::<usize>().max(1)
    }

    pub(super) fn from_owned(t: Tensor, n: usize) -> Self {
        let packed = Self::packed_shape(&t);
        match (t.storage, packed) {
            (Storage::F32(mut data), _) if !t.shape.is_empty() => {
                data.truncate(n * Self::row_len(&t.shape));
                data.shrink_to_fit();
                Kept::Rows { shape: t.shape, used: data }
            }
            (Storage::Quant { mut bytes, .. }, Some(shape)) => {
                bytes.truncate(n * (bytes.len() / shape[0]));
                bytes.shrink_to_fit();
                Kept::Packed { shape, dtype: t.dtype, used: bytes }
            }
            (storage, _) => Kept::Whole(Tensor { shape: t.shape, dtype: t.dtype, storage }),
        }
    }

    pub(super) fn from_borrowed(t: &Tensor, n: usize) -> Self {
        match (&t.storage, Self::packed_shape(t), Self::kept_bytes(t, n)) {
            (Storage::F32(data), _, Some(b)) => Kept::Rows { shape: t.shape.clone(), used: data[..b / 4].to_vec() },
            (Storage::Quant { bytes, .. }, Some(shape), Some(b)) => {
                Kept::Packed { shape, dtype: t.dtype, used: bytes[..b].to_vec() }
            }
            _ => Kept::Whole(t.clone()),
        }
    }

    /// `[n_ctx, n_head_kv, head_dim]` of a packed KV cache whose rows can be sliced: a
    /// format [`kv_cache::try_zeroed`] allocates, a whole number of bytes per position.
    fn packed_shape(t: &Tensor) -> Option<[usize; 3]> {
        let Storage::Quant { bytes, .. } = &t.storage else { return None };
        let shape: [usize; 3] = t.shape.as_slice().try_into().ok()?;
        let packs = matches!(t.dtype, DType::F16 | DType::Q8_0) && shape[0] > 0 && bytes.len() % shape[0] == 0;
        packs.then_some(shape)
    }

    /// Bytes `from_borrowed(t, n)` keeps as rows, or `None` when it keeps `t` whole.
    fn kept_bytes(t: &Tensor, n: usize) -> Option<usize> {
        match &t.storage {
            Storage::F32(data) if !t.shape.is_empty() => Some((n * Self::row_len(&t.shape)).min(data.len()) * 4),
            Storage::Quant { bytes, .. } => Self::packed_shape(t).map(|s| (n * (bytes.len() / s[0])).min(bytes.len())),
            Storage::F32(_) => None,
        }
    }

    /// [`Self::bytes`] of `Self::from_borrowed(t, n)`, without the copy.
    pub(super) fn borrowed_bytes(t: &Tensor, n: usize) -> usize {
        Self::kept_bytes(t, n).unwrap_or_else(|| tensor_bytes(t))
    }

    /// Whether `t` holds `n` plain f32 rows that [`Self::rows_of`] can slice.
    pub(super) fn sliceable(t: &Tensor, n: usize) -> bool {
        matches!(&t.storage, Storage::F32(d) if !t.shape.is_empty() && d.len() >= n * Self::row_len(&t.shape))
    }

    /// Rows `from..to` of `t` (a page of a longer sequence), keeping `t`'s shape so the
    /// pages can be laid back end to end.
    pub(super) fn rows_of(t: &Tensor, from: usize, to: usize) -> Option<Self> {
        match &t.storage {
            Storage::F32(d) if !t.shape.is_empty() => {
                let r = Self::row_len(&t.shape);
                (to * r <= d.len()).then(|| Kept::Rows { shape: t.shape.clone(), used: d[from * r..to * r].to_vec() })
            }
            _ => None,
        }
    }

    /// Pages of plain f32 rows laid end to end, in a tensor of `lead` rows (the pages'
    /// own capacity when `None`). An error for anything else, or without the memory.
    pub(super) fn join(pages: &[&Self], lead: Option<usize>) -> anyhow::Result<Tensor> {
        let rows = pages.iter().map(|page| match page {
            Kept::Rows { shape, used } => Ok((shape, used.as_slice())),
            _ => bail!("a page that is not plain rows"),
        });
        let rows = rows.collect::<anyhow::Result<Vec<_>>>()?;
        let mut shape = rows.last().context("no pages")?.0.clone();
        shape[0] = lead.unwrap_or(shape[0]);
        laid_back(&shape, rows.into_iter().map(|(_, used)| used))
    }

    /// The tensor these rows came from, zeros past them: the allocation a fresh sequence
    /// gets, so an error when that memory cannot be had.
    pub(super) fn restore(&self) -> anyhow::Result<Tensor> {
        match self {
            Kept::Rows { shape, used } => laid_back(shape, [used.as_slice()]),
            Kept::Packed { shape, dtype, used } => {
                let mut t = kv_cache::try_zeroed(*shape, *dtype)?;
                if let Storage::Quant { bytes, .. } = &mut t.storage {
                    bytes[..used.len()].copy_from_slice(used);
                }
                Ok(t)
            }
            Kept::Whole(t) => Ok(t.clone()),
        }
    }
}

/// An f32 tensor of `shape` that starts with `rows` end to end and is zeros past them.
fn laid_back<'a>(shape: &[usize], rows: impl IntoIterator<Item = &'a [f32]>) -> anyhow::Result<Tensor> {
    let mut t = CpuBackend.alloc(shape, DType::F32)?;
    let mut left = t.as_f32_mut()?;
    for row in rows {
        let (to, rest) = left.split_at_mut_checked(row.len()).context("more rows than the tensor holds")?;
        to.copy_from_slice(row);
        left = rest;
    }
    Ok(t)
}

pub(super) fn tensor_bytes(t: &Tensor) -> usize {
    match &t.storage {
        Storage::F32(v) => v.len() * 4,
        Storage::Quant { bytes, .. } => bytes.len(),
    }
}

#[cfg(test)]
#[path = "kept_tests.rs"]
mod tests;
