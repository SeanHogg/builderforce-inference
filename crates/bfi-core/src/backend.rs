use crate::cpu::CpuBackend;
use crate::gpu::GpuBackend;
use crate::{compose, CoreError, DType, Tensor};

#[derive(Clone, Debug)]
pub struct RopeParams {
    pub n_dims: usize,
    /// The context the frequencies were trained for, before any scaling (YaRN reads it).
    pub n_ctx: usize,
    pub freq_base: f32,
    /// `1 / factor` of a stretched context, 1 without scaling.
    pub freq_scale: f32,
    /// How much of YaRN's correction applies: 0 is none (`rope.rs` has the formula).
    pub ext_factor: f32,
    /// The magnitude of the rotation, before YaRN's own (0 reads as 1).
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// rope_dimension_count, often head_dim/2 * 2
    pub n_rot: usize,
    /// `rope` pairs dim `i` with `i + n_rot/2` (llama.cpp NEOX, qwen2/qwen3)
    /// instead of `i + 1` (GPT-J / llama).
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
    /// [`Self::upload_quant`] of a matrix that is only read by row (an embedding table, a
    /// fused weight about to be split), never multiplied: a backend that reorders weights for
    /// its matmuls keeps this one as it is.
    fn upload_table(&self, shape: &[usize], dtype: DType, bytes: &[u8]) -> anyhow::Result<Tensor> {
        self.upload_quant(shape, dtype, bytes)
    }
    /// Like [`Self::upload_quant`], transferring a completed stream buffer.
    fn upload_quant_vec(&self, shape: &[usize], dtype: DType, bytes: Vec<u8>) -> anyhow::Result<Tensor> {
        self.upload_quant(shape, dtype, &bytes)
    }
    /// Like [`Self::upload_table`], transferring a completed stream buffer.
    fn upload_table_vec(&self, shape: &[usize], dtype: DType, bytes: Vec<u8>) -> anyhow::Result<Tensor> {
        self.upload_table(shape, dtype, &bytes)
    }
    /// Dequantize to F32.
    fn dequant(&self, t: &Tensor) -> anyhow::Result<Tensor>;
    /// `weights`: `[n_out, n_in]` quantized or F32; `x`: `[n_tokens, n_in]` F32; out: `[n_tokens, n_out]` F32.
    fn matmul_q(&self, weights: &Tensor, x: &Tensor) -> anyhow::Result<Tensor>;
    /// [`Self::matmul_q`], which may take `spare`, the values of a result the caller is done
    /// with, for its output ([`Self::matmul_swiglu_in`]). The default frees `spare`.
    fn matmul_q_in(&self, spare: Vec<f32>, weights: &Tensor, x: &Tensor) -> anyhow::Result<Tensor> {
        drop(spare);
        self.matmul_q(weights, x)
    }
    fn rms_norm(&self, x: &Tensor, weight: &Tensor, eps: f32) -> anyhow::Result<Tensor>;
    /// `x` is `[n_tokens, n_heads, head_dim]`.
    fn rope(&self, x: &mut Tensor, pos: &[i32], params: &RopeParams) -> anyhow::Result<()>;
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
    /// Causal depthwise conv over time of `x` (`[tokens, channels]`), the rows after those
    /// of the calls before. `kernel` is `[k_len, channels]`: its first row weighs the oldest
    /// token. `history` holds the last `min(n, k_len - 1)` input rows (`None` before the
    /// first token) and is advanced past `x`.
    fn conv1d_causal(&self, x: Tensor, kernel: &Tensor, history: &mut Option<Tensor>) -> anyhow::Result<Tensor>;
    /// The normalized Walsh-Hadamard transform of every `block` (a power of two) of values
    /// of each row, in place: of `x ⊙ signs`, or with `inverse` the transform times `signs`.
    fn hadamard(&self, x: &mut Tensor, block: usize, signs: Option<&[f32]>, inverse: bool) -> anyhow::Result<()>;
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
    /// [`Backend::matmul_swiglu`], which may take `spare`, the values of a result the caller is
    /// done with, for its output: a long prompt's result is new pages from the system every
    /// time it is allocated. The flag is true when the result's values are worth handing to
    /// the next call as its `spare`: only a fused CPU result is. The default frees `spare`.
    fn matmul_swiglu_in(&self, spare: Vec<f32>, gate: &Tensor, up: &Tensor, x: &Tensor) -> anyhow::Result<(Tensor, bool)> {
        drop(spare);
        Ok((self.matmul_swiglu(gate, up, x)?, false))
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

/// The first backend of [`DEVICE_PROBE_ORDER`] that opens (the CPU always does).
fn automatic_backend() -> Box<dyn Backend> {
    DEVICE_PROBE_ORDER.into_iter().find_map(open_backend).unwrap_or_else(|| Box::new(CpuBackend))
}

/// The backend `requested` names, or the automatic choice for `None`, "" and "auto". A name
/// that is unknown, or that this build or machine cannot open, is an error listing what is
/// available: asking for a GPU never silently runs on the CPU.
pub fn select_backend_from(requested: Option<&str>) -> Result<Box<dyn Backend>, CoreError> {
    Ok(named_backend(requested)?.unwrap_or_else(automatic_backend))
}

/// The backend `requested` names, opened; `None` when the choice is automatic.
pub(crate) fn named_backend(requested: Option<&str>) -> Result<Option<Box<dyn Backend>>, CoreError> {
    let Some(name) = requested_name(requested) else {
        return Ok(None);
    };
    let kind = known_kind(name)?;
    open_backend(kind).map(Some).ok_or_else(|| unavailable(name, "not in this build, or no such device opened"))
}

/// The name in `requested`; `None` when the choice is automatic.
pub(crate) fn requested_name(requested: Option<&str>) -> Option<&str> {
    requested.map(str::trim).filter(|n| !n.is_empty() && !n.eq_ignore_ascii_case("auto"))
}

/// The kind `name` means, or the refusal of a name bfi does not know.
pub(crate) fn known_kind(name: &str) -> Result<DeviceKind, CoreError> {
    named_kind(name).ok_or_else(|| unavailable(name, "not a backend bfi knows"))
}

/// Why `name` cannot be honoured, and what can: only here is a device nobody named probed.
pub(crate) fn unavailable(name: &str, why: impl Into<String>) -> CoreError {
    let opens = |k: &DeviceKind| device_available(*k) || crate::gpu::probe_resident(*k).is_some_and(|adapter| adapter.is_ok());
    CoreError::BackendUnavailable {
        name: name.to_string(),
        why: why.into(),
        available: DEVICE_PROBE_ORDER.into_iter().filter(opens).map(DeviceKind::as_str).collect::<Vec<_>>().join(", "),
    }
}

/// [`DeviceKind::parse`], where the names for "the GPU" mean Metal on macOS.
fn named_kind(name: &str) -> Option<DeviceKind> {
    let any_gpu = ["gpu", "wgpu"].iter().any(|n| name.eq_ignore_ascii_case(n));
    if any_gpu && cfg!(target_os = "macos") {
        return Some(DeviceKind::Metal);
    }
    DeviceKind::parse(name)
}

/// What the `BFI_BACKEND` environment variable asks for.
pub(crate) fn env_request() -> Option<String> {
    requested(std::env::var_os("BFI_BACKEND"))
}

/// Lossy: a name that is not Unicode is no backend, and is refused as one rather than ignored.
fn requested(raw: Option<std::ffi::OsString>) -> Option<String> {
    raw.map(|name| name.to_string_lossy().into_owned())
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

    #[cfg(unix)]
    #[test]
    fn regression_a_backend_name_that_is_not_unicode_is_refused_not_ignored() {
        use std::os::unix::ffi::OsStringExt;
        let name = requested(Some(std::ffi::OsString::from_vec(b"cp\xff".to_vec())));
        let refused = select_backend_from(name.as_deref()).err().expect("no such backend").to_string();
        assert!(refused.contains("BFI_BACKEND=cp"), "{refused}");
        assert_eq!(requested(None), None);
    }

    /// `BFI_REQUIRE_GPU` promises a GPU: the backend built for it must find one.
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    #[test]
    fn a_required_gpu_is_available_to_its_backend() {
        let kind = if cfg!(feature = "metal") { DeviceKind::Metal } else { DeviceKind::Vulkan };
        crate::gpu_or_skip(device_available(kind).then_some(()), "the wgpu backend");
    }

    #[test]
    fn select_backend_from_honors_override_or_says_what_is_available() {
        assert_eq!(select_backend_from(Some("cpu")).unwrap().name(), "cpu");
        for (name, kind) in [
            ("cuda", DeviceKind::Cuda),
            ("ROCm", DeviceKind::Rocm),
            ("metal", DeviceKind::Metal),
            ("vulkan", DeviceKind::Vulkan),
        ] {
            match select_backend_from(Some(name)) {
                Ok(b) => assert_eq!(b.name(), kind.as_str(), "{name}"),
                Err(e) => {
                    assert!(!device_available(kind), "{name} is available: {e}");
                    let e = e.to_string();
                    assert!(e.contains(&format!("BFI_BACKEND={name}")) && e.contains("cpu"), "{e}");
                }
            }
        }
        let expected = DEVICE_PROBE_ORDER
            .iter()
            .find(|k| device_available(**k))
            .unwrap();
        for automatic in [None, Some(""), Some(" Auto ")] {
            assert_eq!(select_backend_from(automatic).unwrap().name(), expected.as_str());
        }
    }

    /// An unknown name silently ran whatever came first in the probe order.
    #[test]
    fn regression_an_unknown_backend_name_is_refused() {
        let e = select_backend_from(Some("garbage")).err().expect("no such backend").to_string();
        assert!(e.starts_with("BFI_BACKEND=garbage: not a backend bfi knows; available: "), "{e}");
        assert!(e.ends_with("cpu"), "{e}");
    }

    #[test]
    fn the_names_for_any_gpu_mean_this_platforms_gpu() {
        let gpu = if cfg!(target_os = "macos") { DeviceKind::Metal } else { DeviceKind::Vulkan };
        assert_eq!((named_kind("gpu"), named_kind("WGPU")), (Some(gpu), Some(gpu)));
        assert_eq!(named_kind("vulkan"), Some(DeviceKind::Vulkan));
    }
}
