//! Test [`Backend`]s that run every op on the CPU backend and record the name of each
//! compute op called on them, in order: they pin the backend call sequence of a forward.
//! Uploads are recorded apart ([`Recording::take_uploads`]); allocations and dequantizing are not.
//!
//! What a recording does NOT show: steps the model runs on the host itself
//! (`crate::host_ops`: GeGLU, the embedding and Q scales, cache slicing) and the ops'
//! operands. Two forwards with one recording can still differ in either, so a sequence
//! test needs a value test beside it.

use std::sync::Mutex;

use bfi_core::{Backend, CpuBackend, DType, GatedDeltaParams, KeyWindow, RopeParams, Tensor};

type R<T> = anyhow::Result<T>;

/// Every op recorded and run on the CPU backend.
pub(crate) struct Recording {
    inner: CpuBackend,
    ops: Mutex<Vec<&'static str>>,
    windows: Mutex<Vec<(usize, KeyWindow)>>,
    uploads: Mutex<Vec<(&'static str, Vec<usize>)>>,
    before_upload: Box<dyn Fn() -> R<()> + Send + Sync>,
}

impl Recording {
    pub(crate) fn new() -> Self {
        Self::uploading_after(|| Ok(()))
    }

    /// A backend that runs `before` at each packed upload, whose error is the upload's.
    pub(crate) fn uploading_after(before: impl Fn() -> R<()> + Send + Sync + 'static) -> Self {
        let before_upload = Box::new(before);
        Self { inner: CpuBackend, ops: Mutex::default(), windows: Mutex::default(), uploads: Mutex::default(), before_upload }
    }

    /// The ops recorded since the last call, cleared.
    pub(crate) fn take(&self) -> Vec<&'static str> {
        std::mem::take(&mut *self.ops.lock().unwrap())
    }

    /// The (queries, window) of each windowed attention since the last call, cleared.
    pub(crate) fn take_windows(&self) -> Vec<(usize, KeyWindow)> {
        std::mem::take(&mut *self.windows.lock().unwrap())
    }

    /// The (method, shape) of each packed upload since the last call, sorted and cleared: a
    /// file is read in the model's order or in its own.
    pub(crate) fn take_uploads(&self) -> Vec<(&'static str, Vec<usize>)> {
        let mut uploads = std::mem::take(&mut *self.uploads.lock().unwrap());
        uploads.sort();
        uploads
    }

    fn upload(&self, method: &'static str, shape: &[usize]) -> R<()> {
        self.uploads.lock().unwrap().push((method, shape.to_vec()));
        (self.before_upload)()
    }

    fn rec<T>(&self, op: &'static str, f: impl FnOnce(&CpuBackend) -> T) -> T {
        self.ops.lock().unwrap().push(op);
        f(&self.inner)
    }
}

/// A [`Recording`] that does not implement `attention_cached_window`: the trait's default
/// (`None`) answers, as on a backend without windowed attention.
pub(crate) struct NoWindow(pub(crate) Recording);

impl NoWindow {
    fn rec<T>(&self, op: &'static str, f: impl FnOnce(&CpuBackend) -> T) -> T {
        self.0.rec(op, f)
    }

    fn upload(&self, method: &'static str, shape: &[usize]) -> R<()> {
        self.0.upload(method, shape)
    }
}

/// Every [`Backend`] method both test backends share, forwarded through `self.rec`.
macro_rules! forwarded_ops {
    () => {
        fn name(&self) -> &str {
            "cpu-recording"
        }
        fn alloc(&self, shape: &[usize], dtype: DType) -> R<Tensor> {
            CpuBackend.alloc(shape, dtype)
        }
        fn upload_f32(&self, shape: &[usize], data: &[f32]) -> R<Tensor> {
            CpuBackend.upload_f32(shape, data)
        }
        fn upload_quant(&self, shape: &[usize], dtype: DType, bytes: &[u8]) -> R<Tensor> {
            self.upload("upload_quant", shape)?;
            CpuBackend.upload_quant(shape, dtype, bytes)
        }
        fn upload_table(&self, shape: &[usize], dtype: DType, bytes: &[u8]) -> R<Tensor> {
            self.upload("upload_table", shape)?;
            CpuBackend.upload_table(shape, dtype, bytes)
        }
        fn upload_table_vec(&self, shape: &[usize], dtype: DType, bytes: Vec<u8>) -> R<Tensor> {
            self.upload("upload_table", shape)?;
            CpuBackend.upload_table_vec(shape, dtype, bytes)
        }
        fn dequant(&self, t: &Tensor) -> R<Tensor> {
            CpuBackend.dequant(t)
        }
        fn matmul_q(&self, w: &Tensor, x: &Tensor) -> R<Tensor> {
            self.rec("matmul_q", |b| b.matmul_q(w, x))
        }
        fn rms_norm(&self, x: &Tensor, w: &Tensor, eps: f32) -> R<Tensor> {
            self.rec("rms_norm", |b| b.rms_norm(x, w, eps))
        }
        fn rope(&self, x: &mut Tensor, pos: &[i32], p: &RopeParams) -> R<()> {
            self.rec("rope", |b| b.rope(x, pos, p))
        }
        fn softmax_inplace(&self, x: &mut Tensor) -> R<()> {
            self.rec("softmax_inplace", |b| b.softmax_inplace(x))
        }
        fn silu(&self, x: &Tensor) -> R<Tensor> {
            self.rec("silu", |b| b.silu(x))
        }
        fn swiglu(&self, g: &Tensor, u: &Tensor) -> R<Tensor> {
            self.rec("swiglu", |b| b.swiglu(g, u))
        }
        fn sigmoid(&self, x: &Tensor) -> R<Tensor> {
            self.rec("sigmoid", |b| b.sigmoid(x))
        }
        fn softplus(&self, x: &Tensor) -> R<Tensor> {
            self.rec("softplus", |b| b.softplus(x))
        }
        fn l2_norm(&self, x: &Tensor, eps: f32) -> R<Tensor> {
            self.rec("l2_norm", |b| b.l2_norm(x, eps))
        }
        fn conv1d_causal(&self, x: Tensor, k: &Tensor, h: &mut Option<Tensor>) -> R<Tensor> {
            self.rec("conv1d_causal", |b| b.conv1d_causal(x, k, h))
        }
        fn hadamard(&self, x: &mut Tensor, block: usize, signs: Option<&[f32]>, inverse: bool) -> R<()> {
            self.rec("hadamard", |b| b.hadamard(x, block, signs, inverse))
        }
        fn gated_delta_step(&self, p: GatedDeltaParams<'_>) -> R<Tensor> {
            self.rec("gated_delta_step", |b| b.gated_delta_step(p))
        }
        fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> R<Tensor> {
            self.rec("attention", |b| b.attention(q, k, v, causal))
        }
        fn add(&self, a: &Tensor, x: &Tensor) -> R<Tensor> {
            self.rec("add", |b| b.add(a, x))
        }
        fn mul(&self, a: &Tensor, x: &Tensor) -> R<Tensor> {
            self.rec("mul", |b| b.mul(a, x))
        }
        fn get_rows(&self, w: &Tensor, ids: &[i32]) -> R<Tensor> {
            self.rec("get_rows", |b| b.get_rows(w, ids))
        }
        fn matmul_many(&self, ws: &[&Tensor], x: &Tensor) -> R<Vec<Tensor>> {
            self.rec("matmul_many", |b| b.matmul_many(ws, x))
        }
        fn matmul_swiglu(&self, g: &Tensor, u: &Tensor, x: &Tensor) -> R<Tensor> {
            self.rec("matmul_swiglu", |b| b.matmul_swiglu(g, u, x))
        }
        fn matmul_add(&self, w: &Tensor, x: &Tensor, r: &Tensor) -> R<Tensor> {
            self.rec("matmul_add", |b| b.matmul_add(w, x, r))
        }
        fn kv_store(&self, c: &mut Tensor, off: usize, rows: &Tensor) -> R<()> {
            self.rec("kv_store", |b| b.kv_store(c, off, rows))
        }
        fn attention_cached(&self, q: &Tensor, k: &Tensor, v: &Tensor, n: usize) -> R<Tensor> {
            self.rec("attention_cached", |b| b.attention_cached(q, k, v, n))
        }
    };
}

impl Backend for Recording {
    forwarded_ops!();

    fn attention_cached_window(&self, q: &Tensor, k: &Tensor, v: &Tensor, n: usize, w: KeyWindow) -> R<Option<Tensor>> {
        self.windows.lock().unwrap().push((q.shape[0], w));
        self.rec("attention_cached_window", |b| b.attention_cached_window(q, k, v, n, w))
    }
}

impl Backend for NoWindow {
    forwarded_ops!();
}
