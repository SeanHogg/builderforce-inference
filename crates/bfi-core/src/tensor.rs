use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use crate::error::CoreError;
use crate::interleaved::Interleaved;
use crate::zeroed::{fitting, zeroed_vec};
use crate::DType;

#[derive(Clone, Debug)]
pub enum Storage {
    F32(Vec<f32>),
    /// GGUF rows, as in the file.
    /// `pin` is declared before `bytes`, so a lock is released before its buffer is freed.
    Quant { ggml_id: u32, pin: Pin, bytes: Vec<u8> },
    /// A packed weight in the CPU's own row order. Never a KV cache. Its GGUF rows come from
    /// [`Tensor::packed_rows`]; there is no way to its stored bytes. Nothing writes it once it
    /// is made, so a clone of the tensor shares it.
    Interleaved(Arc<Interleaved>),
}

/// The page lock on a resident weight copy (`bfi_gguf::MlockGuard`, `BFI_MLOCK`), if
/// one was taken: released when the storage drops. A clone owns a new, unlocked buffer,
/// so it clones to no lock.
#[derive(Debug, Default)]
pub struct Pin(Option<bfi_gguf::MlockGuard>);

impl Pin {
    /// No lock.
    pub const NONE: Pin = Pin(None);

    pub fn new(guard: Option<bfi_gguf::MlockGuard>) -> Self {
        Self(guard)
    }

    /// Bytes of whole pages held locked.
    pub fn locked_len(&self) -> usize {
        self.0.as_ref().map_or(0, bfi_gguf::MlockGuard::locked_len)
    }
}

impl Clone for Pin {
    fn clone(&self) -> Self {
        Pin::NONE
    }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub storage: Storage,
}

impl Tensor {
    pub fn f32(shape: Vec<usize>, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), n_elems_of(&shape));
        Self {
            shape,
            dtype: DType::F32,
            storage: Storage::F32(data),
        }
    }

    pub fn n_elems(&self) -> usize {
        n_elems_of(&self.shape)
    }

    pub fn as_f32(&self) -> anyhow::Result<&[f32]> {
        match &self.storage {
            Storage::F32(v) => Ok(v),
            Storage::Quant { .. } | Storage::Interleaved(_) => Err(CoreError::ExpectedF32(self.dtype).into()),
        }
    }

    /// The GGUF bytes of rows `rows` (of the last dimension) of a packed tensor, whatever
    /// order it is stored in: borrowed, or put back in order when it is interleaved. An
    /// error for F32.
    pub fn packed_rows(&self, rows: Range<usize>) -> anyhow::Result<Cow<'_, [u8]>> {
        let n_in = self.shape.last().copied().unwrap_or(0).max(1);
        let n_rows = self.n_elems() / n_in;
        anyhow::ensure!(rows.start <= rows.end && rows.end <= n_rows, "packed rows {rows:?} of {n_rows}");
        match &self.storage {
            Storage::F32(_) => anyhow::bail!("expected packed weights, got {:?}", self.dtype),
            Storage::Quant { bytes, .. } => {
                let row = bfi_gguf::lookup_type(self.dtype.ggml_id())
                    .and_then(|ty| ty.bytes_for_elems(n_in as u64))
                    .ok_or_else(|| anyhow::anyhow!("rows of {n_in} values are not whole {:?} blocks", self.dtype))? as usize;
                Ok(Cow::Borrowed(&bytes[rows.start * row..rows.end * row]))
            }
            Storage::Interleaved(w) => {
                let mut out = zeroed_vec(rows.len() * w.row_bytes())?;
                w.copy_rows(rows, &mut out);
                Ok(Cow::Owned(out))
            }
        }
    }

    /// All of a packed tensor's GGUF bytes ([`Tensor::packed_rows`]).
    pub fn packed_bytes(&self) -> anyhow::Result<Cow<'_, [u8]>> {
        match &self.storage {
            Storage::Quant { bytes, .. } => Ok(Cow::Borrowed(bytes)),
            _ => self.packed_rows(0..self.n_elems() / self.shape.last().copied().unwrap_or(0).max(1)),
        }
    }

    /// Bytes the tensor's values take in memory, as stored.
    pub fn stored_bytes(&self) -> usize {
        match &self.storage {
            Storage::F32(v) => 4 * v.len(),
            Storage::Quant { bytes, .. } => bytes.len(),
            Storage::Interleaved(w) => w.n_bytes(),
        }
    }

    /// `len` bytes to write a packed weight's GGUF rows into, all of them, for
    /// [`crate::Backend::upload_table_vec`]: the memory of `spare`, a weight its owner is done
    /// with, where that is GGUF rows of just this size, holding what it held; else zeros. Any
    /// other `spare` is freed before the new memory is asked for.
    pub fn reuse_packed(spare: Option<Tensor>, len: usize) -> anyhow::Result<Vec<u8>> {
        let spare = spare.map(Tensor::into_packed_memory).unwrap_or_default();
        match fitting(spare, len) {
            Some(memory) => Ok(memory),
            None => zeroed_vec(len),
        }
    }

    /// The memory of GGUF rows their owner is done with. A lock on its pages is released first.
    /// An empty buffer for F32 values and for groups.
    pub(crate) fn into_packed_memory(self) -> Vec<u8> {
        match self.storage {
            Storage::F32(_) | Storage::Interleaved(_) => Vec::new(),
            Storage::Quant { pin, bytes, .. } => {
                drop(pin);
                bytes
            }
        }
    }

    pub fn as_f32_mut(&mut self) -> anyhow::Result<&mut [f32]> {
        match &mut self.storage {
            Storage::F32(v) => Ok(v),
            Storage::Quant { .. } | Storage::Interleaved(_) => Err(CoreError::ExpectedF32(self.dtype).into()),
        }
    }
}

pub(crate) fn n_elems_of(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// `(n_tokens, n_out, n_in)` of `matmul_q(weights [.., n_in], x [.., n_in])` — the one
/// shape check every backend's matmul runs.
pub(crate) fn matmul_dims(weights: &Tensor, x: &Tensor) -> anyhow::Result<(usize, usize, usize)> {
    let err = |msg: String| -> anyhow::Error { CoreError::Shape { op: "matmul_q", msg }.into() };
    if x.shape.is_empty() || weights.shape.is_empty() {
        return Err(err("empty shape".into()));
    }
    let n_in = *x.shape.last().unwrap_or(&0);
    if n_in == 0 || !x.n_elems().is_multiple_of(n_in) {
        return Err(err(format!("bad x shape {:?}: n_in 0 or n_elems not divisible by n_in", x.shape)));
    }
    let w_in = *weights.shape.last().unwrap_or(&0);
    if w_in != n_in {
        return Err(err(format!("weight in-dim {w_in} != x in-dim {n_in}")));
    }
    if !weights.n_elems().is_multiple_of(w_in) {
        return Err(err("weights n_elems not divisible by n_in".into()));
    }
    Ok((x.n_elems() / n_in, weights.n_elems() / w_in, n_in))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_tensor_exposes_shape_dtype_and_elems() {
        let t = Tensor::f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(t.shape, vec![2, 3]);
        assert_eq!(t.dtype, DType::F32);
        assert_eq!(t.n_elems(), 6);
        assert_eq!(t.as_f32().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn a_cloned_pin_holds_no_lock_and_a_pin_releases_its_lock_on_drop() {
        let buf = vec![3u8; 1 << 16];
        let Ok(guard) = bfi_gguf::lock_resident(&buf) else {
            return; // a refused lock (RLIMIT_MEMLOCK) leaves nothing to release
        };
        let pin = Pin::new(Some(guard));
        assert!(pin.locked_len() > 0);
        assert_eq!(pin.clone().locked_len(), 0, "a clone owns a new, unlocked buffer");
        let before = bfi_gguf::mlock_report().released_bytes;
        let n = pin.locked_len() as u64;
        drop(pin);
        assert!(bfi_gguf::mlock_report().released_bytes >= before + n);
    }

    #[test]
    fn quant_storage_is_not_f32() {
        let t = Tensor {
            shape: vec![128],
            dtype: DType::PTQ1_0,
            storage: Storage::Quant {
                ggml_id: DType::PTQ1_0.ggml_id(),
                pin: Pin::NONE,
                bytes: vec![0u8; 28],
            },
        };
        assert_eq!(t.dtype, DType::PTQ1_0);
        assert_eq!(t.n_elems(), 128);
        assert!(t.as_f32().is_err());
        let mut t = t;
        assert!(t.as_f32_mut().is_err());
    }

    #[test]
    fn matmul_dims_checks_shapes_once_for_every_backend() {
        let w = Tensor::f32(vec![3, 4], vec![0.0; 12]);
        let x = Tensor::f32(vec![2, 4], vec![0.0; 8]);
        assert_eq!(matmul_dims(&w, &x).unwrap(), (2, 3, 4));
        let bad = Tensor::f32(vec![2, 5], vec![0.0; 10]);
        assert!(matmul_dims(&w, &bad).unwrap_err().to_string().contains("in-dim"));
        let scalar = Tensor::f32(vec![], vec![0.0]);
        assert!(matmul_dims(&w, &scalar).unwrap_err().to_string().contains("empty shape"));
        let zero_in = Tensor::f32(vec![0], vec![]);
        assert!(matmul_dims(&w, &zero_in).is_err());
    }

    #[test]
    fn clone_copies_storage() {
        let t = Tensor::f32(vec![2], vec![3.0, 4.0]);
        let mut c = t.clone();
        c.as_f32_mut().unwrap()[0] = 9.0;
        assert_eq!(t.as_f32().unwrap(), &[3.0, 4.0]);
        assert_eq!(c.as_f32().unwrap(), &[9.0, 4.0]);
    }
}
