//! [`Kept`]: the used rows of one K or V tensor, without the room it has for more; and that
//! tensor with another number of rows.

use anyhow::{bail, Context};
use bfi_core::{copied, Backend, CpuBackend, DType, Storage, Tensor};

use super::room::kv_rows;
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

    /// The first `n` rows of `t`, copied: an error without the memory for them.
    pub(super) fn from_borrowed(t: &Tensor, n: usize) -> anyhow::Result<Self> {
        Ok(match (&t.storage, Self::packed_shape(t), Self::kept_bytes(t, n)) {
            (Storage::F32(data), _, Some(b)) => Kept::Rows { shape: t.shape.clone(), used: copied(&data[..b / 4])? },
            (Storage::Quant { bytes, .. }, Some(shape), Some(b)) => {
                Kept::Packed { shape, dtype: t.dtype, used: copied(&bytes[..b])? }
            }
            _ => Kept::Whole(copied_tensor(t)?),
        })
    }

    /// `[rows, n_head_kv, head_dim]` of a packed KV cache whose rows can be sliced: a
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
            Storage::F32(_) | Storage::Interleaved(_) => None,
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
    /// pages can be laid back end to end. `None` where there are no such rows, or no memory
    /// for the copy.
    pub(super) fn rows_of(t: &Tensor, from: usize, to: usize) -> Option<Self> {
        match &t.storage {
            Storage::F32(d) if !t.shape.is_empty() => {
                let r = Self::row_len(&t.shape);
                let used = copied(d.get(from * r..to * r)?).ok()?;
                Some(Kept::Rows { shape: t.shape.clone(), used })
            }
            _ => None,
        }
    }

    /// The rows the tensor had room for, used or not.
    pub(super) fn capacity(&self) -> usize {
        let shape: &[usize] = match self {
            Kept::Rows { shape, .. } => shape,
            Kept::Packed { shape, .. } => shape,
            Kept::Whole(t) => &t.shape,
        };
        shape.first().copied().unwrap_or(0)
    }

    /// Pages of plain f32 rows laid end to end, in a tensor of `lead` rows. An error for
    /// anything else, or without the memory.
    pub(super) fn join(pages: &[&Self], lead: usize) -> anyhow::Result<Tensor> {
        let rows = pages.iter().map(|page| match page {
            Kept::Rows { shape, used } => Ok((shape, used.as_slice())),
            _ => bail!("a page that is not plain rows"),
        });
        let rows = rows.collect::<anyhow::Result<Vec<_>>>()?;
        let mut shape = rows.last().context("no pages")?.0.clone();
        shape[0] = lead;
        laid_back(&shape, rows.into_iter().map(|(_, used)| used))
    }

    /// A tensor for a sequence of the first `n` of these tokens: their rows, and zeros up to what a
    /// sequence of that length has ([`kv_rows`]), at the most the length of the tensor they came
    /// from. An error when that memory cannot be had.
    pub(super) fn restore(&self, n: usize) -> anyhow::Result<Tensor> {
        let rows = kv_rows(n, self.capacity());
        match self {
            Kept::Rows { shape, used } => {
                let used = &used[..used.len().min(rows * Self::row_len(shape))];
                laid_back(&with_rows(shape, rows), [used])
            }
            Kept::Packed { shape: [_, heads, dim], dtype, used } => packed_back([rows, *heads, *dim], *dtype, used),
            Kept::Whole(t) => copied_tensor(t),
        }
    }
}

/// `shape` with `rows` rows.
fn with_rows(shape: &[usize], rows: usize) -> Vec<usize> {
    std::iter::once(rows).chain(shape.iter().skip(1).copied()).collect()
}

/// A copy of the cache tensor `t` with `rows` rows, of which the first `n` are `t`'s and the
/// others zeros. An error when its memory cannot be had.
pub(super) fn grown(t: &Tensor, n: usize, rows: usize) -> anyhow::Result<Tensor> {
    const SHORT: &str = "a sequence longer than its cache";
    let had = t.shape.first().copied().unwrap_or(0);
    match &t.storage {
        Storage::F32(values) => {
            let used = values.get(..n * Kept::row_len(&t.shape)).context(SHORT)?;
            laid_back(&with_rows(&t.shape, rows), [used])
        }
        Storage::Quant { bytes, .. } => {
            let &[_, heads, dim] = t.shape.as_slice() else { bail!("a cache of shape {:?}", t.shape) };
            packed_back([rows, heads, dim], t.dtype, bytes.get(..n * (bytes.len() / had.max(1))).context(SHORT)?)
        }
        Storage::Interleaved(_) => bail!("an interleaved weight is not part of a state"),
    }
}

/// Take the rows past the first `rows` off the cache tensor `t`.
pub(super) fn cut(t: &mut Tensor, rows: usize) {
    let had = t.shape[0].max(1);
    match &mut t.storage {
        Storage::F32(values) => values.truncate(values.len() / had * rows),
        Storage::Quant { bytes, .. } => bytes.truncate(bytes.len() / had * rows),
        Storage::Interleaved(_) => panic!("a cache is never interleaved"),
    }
    t.shape[0] = rows;
}

/// A packed cache of `shape` that starts with the rows `used`, as many of them as it has, and is
/// zeros past them.
fn packed_back(shape: [usize; 3], dtype: DType, used: &[u8]) -> anyhow::Result<Tensor> {
    let mut t = kv_cache::try_zeroed(shape, dtype)?;
    if let Storage::Quant { bytes, .. } = &mut t.storage {
        let n = used.len().min(bytes.len());
        bytes[..n].copy_from_slice(&used[..n]);
    }
    Ok(t)
}

/// [`copied`] for a whole tensor.
fn copied_tensor(t: &Tensor) -> anyhow::Result<Tensor> {
    let storage = match &t.storage {
        Storage::F32(values) => Storage::F32(copied(values)?),
        Storage::Quant { ggml_id, pin, bytes } => {
            Storage::Quant { ggml_id: *ggml_id, pin: pin.clone(), bytes: copied(bytes)? }
        }
        Storage::Interleaved(_) => bail!("an interleaved weight is not part of a state"),
    };
    Ok(Tensor { shape: t.shape.clone(), dtype: t.dtype, storage })
}

/// [`copied`] for the recurrent tensors of a state.
pub(super) fn copied_memories(recurrent: &[Option<Tensor>]) -> anyhow::Result<Vec<Option<Tensor>>> {
    recurrent.iter().map(|memory| memory.as_ref().map(copied_tensor).transpose()).collect()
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
    t.stored_bytes()
}

#[cfg(test)]
#[path = "kept_tests.rs"]
mod tests;
