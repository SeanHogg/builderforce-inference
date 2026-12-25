use crate::cpu::CpuBackend;
use crate::gpu::GpuBackend;
use crate::{compose, DType, Tensor};

#[derive(Clone, Debug)]
pub struct RopeParams {
    pub n_dims: usize,
    pub n_ctx: usize,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// rope_dimension_count, often head_dim/2 * 2
    pub n_rot: usize,
    /// rope_multi sections; None = classic RoPE
    pub sections: Option<[usize; 4]>,
    /// `rope` pairs dim `i` with `i + n_rot/2` (llama.cpp NEOX, qwen2/qwen3)
    /// instead of `i + 1` (GPT-J / llama). Ignored by `rope_multi`.
    pub neox: bool,
}

/// One [`Backend::gated_delta_step`]: `t` tokens, `hk` Q/K heads, `hv` V heads (`hv % hk ==
/// 0`, V head `h` reads Q/K head `h % hk`), `d` wide each.
#[derive(Debug)]
pub struct GatedDeltaParams<'a> {
    /// `[t, hk, d]`, as is `k`.
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    /// `[t, hv, d]`
    pub v: &'a Tensor,
    /// `[t, hv]`: the log of the state's decay; `exp` is applied inside the kernel.
    pub g: &'a Tensor,
    /// `[t, hv]`: how much of the prediction error is written to the state.
    pub beta: &'a Tensor,
    /// `[hv, d, d]` recurrent state, zeros before the first token; a row per V component.
    pub state: &'a mut Tensor,
}

/// The sliding window of [`Backend::attention_cached_window`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyWindow {
    /// Keys each query row sees, its own position's included.
    pub keys: usize,
    /// Tokens of the whole forward step the queries are a chunk of: it picks the thread
    /// pool, so every chunk of a step runs where the rest of the step does.
    pub n_tokens: usize,
}

impl KeyWindow {
    /// The first key a query at absolute position `p` sees (llama.cpp
    /// `LLAMA_SWA_TYPE_STANDARD`: key `p0` is masked when `p - p0 >= keys`).
    pub fn first_key(&self, p: usize) -> usize {
        (p + 1).saturating_sub(self.keys)
    }
}

pub trait Backend: Send + Sync {
    fn name(&self) -> &str;
    fn alloc(&self, shape: &[usize], dtype: DType) -> anyhow::Result<Tensor>;
    fn upload_f32(&self, shape: &[usize], data: &[f32]) -> anyhow::Result<Tensor>;
    /// [`Self::upload_f32`] of data the caller is done with: a backend with host storage
    /// keeps the buffer instead of copying it.
    fn upload_f32_vec(&self, shape: &[usize], data: Vec<f32>) -> anyhow::Result<Tensor> {
        self.upload_f32(shape, &data)
    }
    /// Host→device upload of F32 data (PRD 5.2 `upload`).
    fn upload(&self, shape: &[usize], data: &[f32]) -> anyhow::Result<Tensor> {
        self.upload_f32(shape, data)
    }
    fn upload_quant(&self, shape: &[usize], dtype: DType, bytes: &[u8]) -> anyhow::Result<Tensor>;
    /// Dequantize to F32.
    fn dequant(&self, t: &Tensor) -> anyhow::Result<Tensor>;
    /// `weights`: `[n_out, n_in]` quantized or F32; `x`: `[n_tokens, n_in]` F32; out: `[n_tokens, n_out]` F32.
    fn matmul_q(&self, weights: &Tensor, x: &Tensor) -> anyhow::Result<Tensor>;
    fn rms_norm(&self, x: &Tensor, weight: &Tensor, eps: f32) -> anyhow::Result<Tensor>;
    /// `x` is `[n_tokens, n_heads, head_dim]`.
    fn rope(&self, x: &mut Tensor, pos: &[i32], params: &RopeParams) -> anyhow::Result<()>;
    fn rope_multi(&self, x: &mut Tensor, pos: &[i32], params: &RopeParams) -> anyhow::Result<()>;
    /// Softmax over the last dim. On the CPU a non-finite entry (`±inf`, NaN) weighs 0
    /// and a row with no finite entry, or holding `+inf`, is all zeros (`cpu::elementwise`).
    fn softmax_inplace(&self, x: &mut Tensor) -> anyhow::Result<()>;
    /// Softmax over the last dim, returning a new tensor (PRD 5.2 `softmax`).
    fn softmax(&self, x: &Tensor) -> anyhow::Result<Tensor> {
        let mut y = x.clone();
        self.softmax_inplace(&mut y)?;
        Ok(y)
    }
    fn silu(&self, x: &Tensor) -> anyhow::Result<Tensor>;
    /// `silu(gate) * up`
    fn swiglu(&self, gate: &Tensor, up: &Tensor) -> anyhow::Result<Tensor>;
    fn sigmoid(&self, x: &Tensor) -> anyhow::Result<Tensor>;
    fn softplus(&self, x: &Tensor) -> anyhow::Result<Tensor>;
    /// L2 normalize along the last dim.
    fn l2_norm(&self, x: &Tensor, eps: f32) -> anyhow::Result<Tensor>;
    /// `x`: `[tokens, channels]`; `kernel`: `[channels, k_len]` or `[k_len]` broadcast.
    /// Causal depthwise conv over time; the kernel's first entry weighs the oldest token.
    fn conv1d_causal(&self, x: &Tensor, kernel: &Tensor) -> anyhow::Result<Tensor>;
    /// The gated delta net over `p`'s tokens, advancing its state; `[t, hv, d]`.
    fn gated_delta_step(&self, p: GatedDeltaParams<'_>) -> anyhow::Result<Tensor>;
    /// `q`: `[t, hq, d]`, `k`: `[tk, hkv, d]`, `v`: `[tk, hkv, d]`; GQA: `hq % hkv == 0`.
    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> anyhow::Result<Tensor>;
    fn add(&self, a: &Tensor, b: &Tensor) -> anyhow::Result<Tensor>;
    fn mul(&self, a: &Tensor, b: &Tensor) -> anyhow::Result<Tensor>;
    /// `weight` `[n_vocab, n_embd]` maybe quant; out `[ids.len(), n_embd]` F32.
    fn get_rows(&self, weight: &Tensor, ids: &[i32]) -> anyhow::Result<Tensor>;

    // Fused ops. Each default composes the ops above; a backend may override one to
    // share the activation work and run it as one pass, with the same results.

    /// `x · Wᵢᵀ` for every `ws[i]` against the same `x` (Q/K/V).
    fn matmul_many(&self, ws: &[&Tensor], x: &Tensor) -> anyhow::Result<Vec<Tensor>> {
        ws.iter().map(|w| self.matmul_q(w, x)).collect()
    }
    /// `swiglu(x · Gᵀ, x · Uᵀ)`.
    fn matmul_swiglu(&self, gate: &Tensor, up: &Tensor, x: &Tensor) -> anyhow::Result<Tensor> {
        compose::matmul_swiglu(self, gate, up, x)
    }
    /// `add(residual, x · Wᵀ)`.
    fn matmul_add(&self, w: &Tensor, x: &Tensor, residual: &Tensor) -> anyhow::Result<Tensor> {
        compose::matmul_add(self, w, x, residual)
    }
    /// Write `rows` (`[t, hkv, d]` F32) into the KV cache `cache` (`[cap, hkv, d]`) at row
    /// `offset`, in the cache's own dtype. The default stores F32 caches only.
    fn kv_store(&self, cache: &mut Tensor, offset: usize, rows: &Tensor) -> anyhow::Result<()> {
        compose::kv_store_f32(cache, offset, rows)
    }
    /// [`Backend::attention`] of `q` over the first `n_kv` rows of the KV caches (as
    /// [`Backend::kv_store`] wrote them), causal with `q`'s rows the LAST of the `n_kv`.
    fn attention_cached(&self, q: &Tensor, k: &Tensor, v: &Tensor, n_kv: usize) -> anyhow::Result<Tensor> {
        compose::attention_cached(self, q, k, v, n_kv)
    }
    /// [`Backend::attention_cached`] with each query row (at position `p`) also blind to
    /// keys before `p + 1 - window.keys` (llama.cpp `LLAMA_SWA_TYPE_STANDARD`), every row equal
    /// bit for bit to `attention_cached` of that row alone over its window's keys. The caches
    /// are whole: a backend reads no row before the first query's window. `None`:
    /// this backend has no windowed attention, and the caller attends row by row.
    fn attention_cached_window(&self, q: &Tensor, k: &Tensor, v: &Tensor, n_kv: usize, window: KeyWindow) -> anyhow::Result<Option<Tensor>> {
        let _ = (q, k, v, n_kv, window);
        Ok(None)
    }
}

/// Device names accepted by `BFI_BACKEND` (case-insensitive).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Cuda,
    Rocm,
    Metal,
    Vulkan,
    Cpu,
}

impl DeviceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DeviceKind::Cuda => "cuda",
            DeviceKind::Rocm => "rocm",
            DeviceKind::Metal => "metal",
            DeviceKind::Vulkan => "vulkan",
            DeviceKind::Cpu => "cpu",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cuda" | "nvidia" => Some(Self::Cuda),
            "rocm" | "hip" | "amd" => Some(Self::Rocm),
            "metal" | "mps" => Some(Self::Metal),
            "vulkan" | "wgpu" | "gpu" => Some(Self::Vulkan),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }
}

/// Default probe order from PRD 5.2: CUDA > ROCm > Metal > Vulkan > CPU.
pub const DEVICE_PROBE_ORDER: [DeviceKind; 5] = [
    DeviceKind::Cuda,
    DeviceKind::Rocm,
    DeviceKind::Metal,
    DeviceKind::Vulkan,
    DeviceKind::Cpu,
];

/// Whether this build can open `kind`. GPU kinds are true only when the
/// matching CubeCL feature is compiled *and* the device enumerates.
pub fn device_available(kind: DeviceKind) -> bool {
    match kind {
        DeviceKind::Cpu => true,
        other => crate::gpu::probe(other),
    }
}

pub fn open_backend(kind: DeviceKind) -> Option<Box<dyn Backend>> {
    match kind {
        DeviceKind::Cpu => Some(Box::new(CpuBackend)),
        DeviceKind::Cuda | DeviceKind::Rocm | DeviceKind::Metal | DeviceKind::Vulkan => {
            GpuBackend::try_open(kind).map(|b| Box::new(b) as Box<dyn Backend>)
        }
    }
}

/// Resolve an optional `BFI_BACKEND` override, then walk the remaining probe
/// order so a requested GPU with no compiled kernel still lands on CPU.
pub fn select_backend_from(override_name: Option<&str>) -> Box<dyn Backend> {
    let requested = override_name.and_then(DeviceKind::parse);
    let mut order: Vec<DeviceKind> = Vec::with_capacity(DEVICE_PROBE_ORDER.len());
    if let Some(first) = requested {
        order.push(first);
    }
    for k in DEVICE_PROBE_ORDER {
        if Some(k) != requested {
            order.push(k);
        }
    }
    for k in order {
        if let Some(b) = open_backend(k) {
            return b;
        }
    }
    Box::new(CpuBackend)
}

/// Automatic device selection. Honors `BFI_BACKEND`; missing GPU features or
/// devices fall through to CPU.
pub fn select_backend() -> Box<dyn Backend> {
    select_backend_from(std::env::var("BFI_BACKEND").ok().as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_starts_w_minus_one_keys_back() {
        let first = |p| KeyWindow { keys: 4, n_tokens: 1 }.first_key(p);
        assert_eq!((first(0), first(3), first(4), first(9)), (0, 0, 1, 6));
    }

    #[test]
    fn device_kind_parse_aliases() {
        assert_eq!(DeviceKind::parse("CUDA"), Some(DeviceKind::Cuda));
        assert_eq!(DeviceKind::parse(" nvidia "), Some(DeviceKind::Cuda));
        assert_eq!(DeviceKind::parse("HIP"), Some(DeviceKind::Rocm));
        assert_eq!(DeviceKind::parse("mps"), Some(DeviceKind::Metal));
        assert_eq!(DeviceKind::parse("wgpu"), Some(DeviceKind::Vulkan));
        assert_eq!(DeviceKind::parse("cpu"), Some(DeviceKind::Cpu));
        assert_eq!(DeviceKind::parse("nope"), None);
    }

    #[test]
    fn probe_order_is_cuda_rocm_metal_vulkan_cpu() {
        assert_eq!(
            DEVICE_PROBE_ORDER,
            [
                DeviceKind::Cuda,
                DeviceKind::Rocm,
                DeviceKind::Metal,
                DeviceKind::Vulkan,
                DeviceKind::Cpu,
            ]
        );
        assert!(device_available(DeviceKind::Cpu));
        for kind in [
            DeviceKind::Cuda,
            DeviceKind::Rocm,
            DeviceKind::Metal,
            DeviceKind::Vulkan,
        ] {
            assert_eq!(
                open_backend(kind).is_some(),
                device_available(kind),
                "{kind:?}"
            );
        }
        assert_eq!(open_backend(DeviceKind::Cpu).unwrap().name(), "cpu");
        // Default cargo test compiles no GPU feature, so CUDA cannot open.
        if !cfg!(feature = "cuda") {
            assert!(!device_available(DeviceKind::Cuda));
            assert!(open_backend(DeviceKind::Cuda).is_none());
        }
    }

    #[test]
    fn select_backend_from_honors_override_and_falls_back() {
        assert_eq!(select_backend_from(Some("cpu")).name(), "cpu");
        for (name, kind) in [
            ("cuda", DeviceKind::Cuda),
            ("ROCm", DeviceKind::Rocm),
            ("metal", DeviceKind::Metal),
            ("vulkan", DeviceKind::Vulkan),
        ] {
            let b = select_backend_from(Some(name));
            if device_available(kind) {
                assert_eq!(b.name(), kind.as_str(), "{name}");
            } else {
                let expected = DEVICE_PROBE_ORDER
                    .iter()
                    .find(|k| device_available(**k))
                    .unwrap();
                assert_eq!(
                    b.name(),
                    expected.as_str(),
                    "{name} falls through to first available"
                );
            }
        }
        let expected = DEVICE_PROBE_ORDER
            .iter()
            .find(|k| device_available(**k))
            .unwrap();
        assert_eq!(select_backend_from(Some("garbage")).name(), expected.as_str());
        assert_eq!(select_backend_from(None).name(), expected.as_str());
    }
}
