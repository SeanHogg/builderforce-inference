//! A test [`Backend`] that runs every op on the CPU backend and records the name of each
//! compute op called on it, in order: pins the exact backend call sequence of a forward.
//! Uploads, allocations and dequantizing (model loading) are not recorded.

use std::sync::Mutex;

use bfi_core::{Backend, CpuBackend, DType, GatedDeltaParams, RopeParams, Tensor};

type R<T> = anyhow::Result<T>;

pub(crate) struct Recording {
    inner: CpuBackend,
    ops: Mutex<Vec<&'static str>>,
}

impl Recording {
    pub(crate) fn new() -> Self {
        Self { inner: CpuBackend, ops: Mutex::new(Vec::new()) }
    }

    /// The ops recorded since the last call, cleared.
    pub(crate) fn take(&self) -> Vec<&'static str> {
        std::mem::take(&mut *self.ops.lock().unwrap())
    }

    fn rec<T>(&self, op: &'static str, f: impl FnOnce(&CpuBackend) -> T) -> T {
        self.ops.lock().unwrap().push(op);
        f(&self.inner)
    }
}

impl Backend for Recording {
    fn name(&self) -> &str {
        "cpu-recording"
    }
    fn alloc(&self, shape: &[usize], dtype: DType) -> R<Tensor> {
        self.inner.alloc(shape, dtype)
    }
    fn upload_f32(&self, shape: &[usize], data: &[f32]) -> R<Tensor> {
        self.inner.upload_f32(shape, data)
    }
    fn upload_quant(&self, shape: &[usize], dtype: DType, bytes: &[u8]) -> R<Tensor> {
        self.inner.upload_quant(shape, dtype, bytes)
    }
    fn dequant(&self, t: &Tensor) -> R<Tensor> {
        self.inner.dequant(t)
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
    fn rope_multi(&self, x: &mut Tensor, pos: &[i32], p: &RopeParams) -> R<()> {
        self.rec("rope_multi", |b| b.rope_multi(x, pos, p))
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
    fn conv1d_causal(&self, x: &Tensor, k: &Tensor) -> R<Tensor> {
        self.rec("conv1d_causal", |b| b.conv1d_causal(x, k))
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
    fn attention_cached_window(&self, q: &Tensor, k: &Tensor, v: &Tensor, n: usize, w: usize) -> R<Option<Tensor>> {
        self.rec("attention_cached_window", |b| b.attention_cached_window(q, k, v, n, w))
    }
}
