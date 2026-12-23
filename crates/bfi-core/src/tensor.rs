use crate::error::CoreError;
use crate::DType;

#[derive(Clone, Debug)]
pub enum Storage {
    F32(Vec<f32>),
    /// `pin` is declared before `bytes`, so a lock is released before its buffer is freed.
    Quant { ggml_id: u32, pin: Pin, bytes: Vec<u8> },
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
            Storage::Quant { .. } => Err(CoreError::ExpectedF32(self.dtype).into()),
        }
    }

    pub fn as_f32_mut(&mut self) -> anyhow::Result<&mut [f32]> {
        match &mut self.storage {
            Storage::F32(v) => Ok(v),
            Storage::Quant { .. } => Err(CoreError::ExpectedF32(self.dtype).into()),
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
