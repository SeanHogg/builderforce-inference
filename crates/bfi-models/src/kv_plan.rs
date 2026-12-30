//! How many tokens of KV cache a device can serve. Pure arithmetic, no GPU:
//! `BfiEngine` sizes its cache with it, and the TypeScript side calls the
//! same function (`BfiEngine.contextFor`) to predict the served context before
//! downloading a model.
//!
//! ```text
//! bytes_per_elem = f16 ? 2 : 4
//! per_token      = n_layer · 2 · n_head_kv · head_dim · bytes_per_elem   (K and V, every layer)
//! per_buffer_row = n_head_kv · head_dim · bytes_per_elem                 (one layer's K or V)
//! ctx = min(trained_ctx,
//!           floor(kv_budget_bytes / per_token),
//!           floor(max_buffer_bytes / per_buffer_row))
//! ctx = ctx ≥ 256 ? floor(ctx / 256) · 256 : ctx
//! ```
//!
//! The budget caps *total* KV memory (each layer's K and V are separate
//! buffers); `max_buffer_bytes` is the largest single storage binding the
//! device allows (`min(maxStorageBufferBindingSize, maxBufferSize)`, see
//! [`kv_buffer_limit`]).
//!
//! A model with recurrent layers has no K/V for them: `n_layer` counts its full-attention
//! layers, and what the others keep comes off the budget first ([`SequenceShape`]).
//!
//! A model whose values are a part of its key rows has one tensor a layer, not two: the 2 of
//! `per_token` is [`KvValues::tensors`].

use bfi_core::DType;

/// Default total KV-cache budget (2 GiB).
pub const DEFAULT_KV_BUDGET_BYTES: u64 = 2 << 30;
/// WebGPU's guaranteed `maxStorageBufferBindingSize` (128 MiB).
pub const WEBGPU_MIN_BINDING_BYTES: u64 = 128 << 20;
/// Served contexts are rounded down to a multiple of this.
pub const CONTEXT_STEP: usize = 256;
/// Allocation retries halve the context down to this floor (or the trained
/// context, if smaller), never below.
pub const CONTEXT_FLOOR: usize = 2048;

/// Where a layer's cache keeps its value rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum KvValues {
    /// In a tensor of their own, as long as the key rows.
    #[default]
    Separate,
    /// They are the first numbers of the key rows, and stored nowhere else (`crate::mla`).
    InKeyRow,
}

impl KvValues {
    /// The tensors a layer's cache is made of.
    pub fn tensors(self) -> u64 {
        match self {
            KvValues::Separate => 2,
            KvValues::InKeyRow => 1,
        }
    }
}

/// The KV-relevant shape of a decoder (from GGUF metadata).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvShape {
    pub n_layer: usize,
    pub n_head_kv: usize,
    /// The length of one key row.
    pub head_dim: usize,
    pub values: KvValues,
    pub trained_ctx: usize,
}

/// What a sequence of a model keeps, each layer by its kind (`crate::layer_kinds`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceShape {
    /// The KV cache: `n_layer` counts the full-attention layers, the only ones with K/V.
    pub kv: KvShape,
    /// Bytes the recurrent layers keep between them, the same at every context.
    pub recurrent_bytes: u64,
}

impl From<KvShape> for SequenceShape {
    /// A model whose every layer is full attention.
    fn from(kv: KvShape) -> Self {
        Self { kv, recurrent_bytes: 0 }
    }
}

impl SequenceShape {
    /// The part of a budget for sequence state that is left for K/V.
    pub fn kv_budget(&self, budget_bytes: u64) -> u64 {
        budget_bytes.saturating_sub(self.recurrent_bytes)
    }

    /// [`cpu_served_context`] in a budget that also holds the recurrent layers' state.
    pub fn cpu_served_context(&self, budget_bytes: u64, kv: DType) -> usize {
        cpu_served_context(&self.kv, self.kv_budget(budget_bytes), kv)
    }

    /// [`cpu_memory_bytes`], the recurrent layers' state included.
    pub fn cpu_memory_bytes(&self, weight_bytes: u64, ctx: usize, kv: DType) -> u64 {
        cpu_memory_bytes(weight_bytes, &self.kv, ctx, kv).saturating_add(self.recurrent_bytes)
    }
}

/// What a layer's attention holds at once during a step, besides the K/V. All of it is given
/// back before the next layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepMemory {
    /// Bytes for each token of the step.
    pub per_token: u64,
    /// Bytes whatever the step's length.
    pub fixed: u64,
}

impl StepMemory {
    /// The bytes of a step of `n_tokens`.
    pub fn bytes(&self, n_tokens: u64) -> u64 {
        self.per_token.saturating_mul(n_tokens).saturating_add(self.fixed)
    }
}

/// The GPU cache type: f16 or f32.
fn gpu_kv(f16: bool) -> DType {
    if f16 {
        DType::F16
    } else {
        DType::F32
    }
}

/// K + V bytes per token across all layers, the cache stored as `kv`
/// (`crate::kv_cache::row_bytes`: `Q8_0` is 34 bytes per 32 values).
pub fn kv_bytes_per_token_as(s: &KvShape, kv: DType) -> u64 {
    s.values.tensors() * s.n_layer as u64 * crate::kv_cache::row_bytes(kv, s.n_head_kv, s.head_dim)
}

/// K + V bytes per token across all layers (f16 or f32).
pub fn kv_bytes_per_token(s: &KvShape, f16: bool) -> u64 {
    kv_bytes_per_token_as(s, gpu_kv(f16))
}

/// Bytes of one layer's K (or V) buffer at `ctx` tokens (f16 or f32).
pub fn kv_buffer_bytes(s: &KvShape, f16: bool, ctx: usize) -> u64 {
    ctx as u64 * crate::kv_cache::row_bytes(gpu_kv(f16), s.n_head_kv, s.head_dim)
}

/// The context the engine will try first (see the module formula).
pub fn served_context(s: &KvShape, f16: bool, kv_budget_bytes: u64, max_buffer_bytes: u64) -> usize {
    served_context_as(s, gpu_kv(f16), kv_budget_bytes, max_buffer_bytes)
}

/// [`served_context`] for a cache stored as `kv`.
pub fn served_context_as(s: &KvShape, kv: DType, kv_budget_bytes: u64, max_buffer_bytes: u64) -> usize {
    let per_token = kv_bytes_per_token_as(s, kv).max(1);
    let per_row = crate::kv_cache::row_bytes(kv, s.n_head_kv, s.head_dim).max(1);
    let cap = (kv_budget_bytes / per_token).min(max_buffer_bytes / per_row);
    let cap = (cap.min(usize::MAX as u64) as usize).min(s.trained_ctx);
    round_ctx(cap)
}

fn round_ctx(n: usize) -> usize {
    if n >= CONTEXT_STEP {
        n / CONTEXT_STEP * CONTEXT_STEP
    } else {
        n.max(1)
    }
}

/// Default KV budget on the CPU backend (512 MiB). The cache lives in wasm memory next
/// to the packed weights, so it is budgeted far tighter than VRAM.
pub const DEFAULT_CPU_KV_BUDGET_BYTES: u64 = 512 << 20;
/// wasm32's linear-memory ceiling (65 536 pages of 64 KiB). Weights, KV cache and the
/// working set all live inside it on the CPU backend.
pub const WASM32_MEMORY_BYTES: u64 = 4 << 30;
/// Headroom kept for activations, the tokenizer, the one tensor being streamed in and
/// allocator slack, on top of weights + KV.
pub const CPU_WORKING_SET_BYTES: u64 = 256 << 20;
/// The share of the device's RAM the CPU backend plans to use: a browser tab never gets
/// the whole machine, so a model is offered only when it fits half of it.
pub const DEVICE_MEMORY_SHARE_DIVISOR: u64 = 2;
/// The RAM assumed where the host cannot read it (no `navigator.deviceMemory`: Safari,
/// Firefox, iOS) — conservative, so a phone is never offered a model it cannot hold.
pub const ASSUMED_DEVICE_MEMORY_BYTES: u64 = 2 << 30;
/// The RAM a HOST assumes for an unreported DESKTOP (Firefox and Safari on a desktop
/// report no `navigator.deviceMemory`): half of it is wasm32's 4 GiB cap, so a desktop
/// is not held to a phone's budget. The host decides mobile vs desktop (it can read the
/// user agent); the wasm's own `support()` keeps the conservative
/// [`ASSUMED_DEVICE_MEMORY_BYTES`].
pub const ASSUMED_DESKTOP_MEMORY_BYTES: u64 = 8 << 30;

/// The memory the CPU backend may plan to use here: wasm32's ceiling, or the device's
/// share ([`DEVICE_MEMORY_SHARE_DIVISOR`]) when that is smaller — with
/// [`ASSUMED_DEVICE_MEMORY_BYTES`] standing in for a RAM nobody reports. The ONE rule;
/// `BfiEngine.support()` reports it and `packages/local-inference`'s fit reads the same
/// constants (generated from this file at vendor time).
pub fn cpu_memory_ceiling(device_memory_bytes: Option<u64>) -> u64 {
    let device = device_memory_bytes.filter(|b| *b > 0).unwrap_or(ASSUMED_DEVICE_MEMORY_BYTES);
    WASM32_MEMORY_BYTES.min(device / DEVICE_MEMORY_SHARE_DIVISOR)
}

/// The context the CPU backend serves: a `kv` cache (no per-buffer cap — host memory
/// has no storage-binding limit) under `kv_budget_bytes`, never above the trained
/// context. A smaller cache type serves more context in the same budget.
pub fn cpu_served_context(s: &KvShape, kv_budget_bytes: u64, kv: DType) -> usize {
    served_context_as(s, kv, kv_budget_bytes, u64::MAX)
}

/// Memory the CPU backend needs to hold a model: its packed weights, a `ctx`-token
/// `kv` cache and [`CPU_WORKING_SET_BYTES`]. Compared against [`WASM32_MEMORY_BYTES`].
pub fn cpu_memory_bytes(weight_bytes: u64, s: &KvShape, ctx: usize, kv: DType) -> u64 {
    weight_bytes + kv_bytes_per_token_as(s, kv) * ctx as u64 + CPU_WORKING_SET_BYTES
}

/// The largest single KV buffer the device serves: `min(binding, buffer)` of
/// whichever limits are known, [`WEBGPU_MIN_BINDING_BYTES`] when neither is.
/// Both the engine (adapter limits) and `contextFor` (caller-supplied limits)
/// go through this, so the prediction and the load agree.
pub fn kv_buffer_limit(binding_bytes: Option<u64>, buffer_bytes: Option<u64>) -> u64 {
    match (binding_bytes.filter(|b| *b > 0), buffer_bytes.filter(|b| *b > 0)) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => WEBGPU_MIN_BINDING_BYTES,
    }
}

/// Contexts to try, largest first: `start`, then halvings, ending at
/// `min(CONTEXT_FLOOR, trained_ctx)`. A `start` already below that floor (a
/// small budget or binding) is tried as-is: `[start]`. The first entry is
/// always what [`served_context`] predicted, so `contextFor` matches what
/// `load` serves when the first allocation succeeds.
pub fn retry_contexts(start: usize, s: &KvShape) -> Vec<usize> {
    let floor = CONTEXT_FLOOR.min(s.trained_ctx).max(1);
    let mut out = Vec::new();
    let mut c = start.min(s.trained_ctx).max(1);
    if c <= floor {
        out.push(c);
        return out;
    }
    while c > floor {
        out.push(c);
        c = round_ctx(c / 2).max(floor);
    }
    out.push(floor);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // Shapes from the HF configs of prism-ml/Bonsai-{8B,4B,1.7B}-unpacked
    // (num_hidden_layers, num_key_value_heads, head_dim, max_position_embeddings).
    /// Bonsai 8B: 36 layers, 8 KV heads, head_dim 128, 65 536 trained.
    const B8: KvShape = KvShape { n_layer: 36, n_head_kv: 8, head_dim: 128, values: KvValues::Separate, trained_ctx: 65_536 };
    /// Bonsai 4B: 36 layers, 8 KV heads, head_dim 128, 32 768 trained.
    const B4: KvShape = KvShape { n_layer: 36, n_head_kv: 8, head_dim: 128, values: KvValues::Separate, trained_ctx: 32_768 };
    /// Bonsai 1.7B: 28 layers, 8 KV heads, head_dim 128, 32 768 trained.
    const B17: KvShape = KvShape { n_layer: 28, n_head_kv: 8, head_dim: 128, values: KvValues::Separate, trained_ctx: 32_768 };

    #[test]
    fn values_kept_in_the_key_row_are_counted_once() {
        // DeepSeek V3: 61 layers, rows of 512 compressed and 64 position numbers.
        let v3 = KvShape { n_layer: 61, n_head_kv: 1, head_dim: 576, values: KvValues::InKeyRow, trained_ctx: 163_840 };
        assert_eq!(kv_bytes_per_token_as(&v3, DType::F16), 61 * 576 * 2);
        assert_eq!(kv_bytes_per_token_as(&v3, DType::Q8_0), 61 * 576 / 32 * 34);
        let twice = KvShape { values: KvValues::Separate, ..v3 };
        assert_eq!(kv_bytes_per_token(&twice, false), 2 * kv_bytes_per_token(&v3, false));
        assert_eq!(kv_buffer_bytes(&twice, true, 10), kv_buffer_bytes(&v3, true, 10), "one tensor is as large");
        assert_eq!(cpu_memory_bytes(0, &v3, 8192, DType::F16) - CPU_WORKING_SET_BYTES, 8192 * 70_272);
        assert_eq!(cpu_served_context(&v3, 70_272 * 1024, DType::F16), 1024);
    }

    #[test]
    fn bonsai_served_contexts_at_default_budget() {
        let b = DEFAULT_KV_BUDGET_BYTES;
        let m = WEBGPU_MIN_BINDING_BYTES;
        assert_eq!(kv_bytes_per_token(&B8, true), 147_456);
        assert_eq!(served_context(&B8, true, b, m), 14_336);
        assert_eq!(served_context(&B8, false, b, m), 7_168);
        assert_eq!(served_context(&B4, true, b, m), 14_336);
        assert_eq!(served_context(&B4, false, b, m), 7_168);
        assert_eq!(served_context(&B17, true, b, m), 18_688);
        assert_eq!(served_context(&B17, false, b, m), 9_216);
    }

    #[test]
    fn trained_context_and_binding_cap() {
        let small = KvShape { trained_ctx: 4096, ..B17 };
        assert_eq!(served_context(&small, true, u64::MAX, u64::MAX), 4096);
        // 1 MiB binding / (8·128·2 B per row) = 512 tokens.
        assert_eq!(served_context(&B8, true, u64::MAX, 1 << 20), 512);
    }

    #[test]
    fn retries_halve_to_the_floor() {
        assert_eq!(retry_contexts(14_336, &B8), vec![14_336, 7_168, 3_584, 2_048]);
        assert_eq!(retry_contexts(2_048, &B8), vec![2_048]);
        let tiny = KvShape { trained_ctx: 32, ..B8 };
        assert_eq!(retry_contexts(32, &tiny), vec![32]);
    }

    #[test]
    fn start_below_the_floor_is_tried_as_is() {
        // A small budget plans under 2 048: that context is still attempted.
        assert_eq!(retry_contexts(1_000, &B8), vec![1_000]);
        assert_eq!(retry_contexts(1, &B8), vec![1]);
        let planned = served_context(&B8, true, 64 << 20, WEBGPU_MIN_BINDING_BYTES);
        assert!(planned < CONTEXT_FLOOR);
        assert_eq!(retry_contexts(planned, &B8).first(), Some(&planned));
    }

    #[test]
    fn first_retry_is_the_prediction() {
        for (budget, f16) in [(DEFAULT_KV_BUDGET_BYTES, true), (DEFAULT_KV_BUDGET_BYTES, false), (16 << 20, true)] {
            let planned = served_context(&B17, f16, budget, WEBGPU_MIN_BINDING_BYTES);
            assert_eq!(retry_contexts(planned, &B17)[0], planned);
        }
    }

    #[test]
    fn bonsai_cpu_contexts_and_memory_at_the_default_budget() {
        let b = DEFAULT_CPU_KV_BUDGET_BYTES;
        // f32 KV: 1.7B is 229 376 B/token, 4B / 8B 294 912 B/token.
        assert_eq!(cpu_served_context(&B17, b, DType::F32), 2_304);
        assert_eq!(cpu_served_context(&B4, b, DType::F32), 1_792);
        assert_eq!(cpu_served_context(&B8, b, DType::F32), 1_792);
        // Packed weights + KV + working set: every Bonsai fits wasm32's 4 GiB.
        for (weights, shape) in [(248_302_272u64, B17), (572_270_624, B4), (1_158_654_496, B8)] {
            let need = cpu_memory_bytes(weights, &shape, cpu_served_context(&shape, b, DType::F32), DType::F32);
            assert!(need < WASM32_MEMORY_BYTES, "{need}");
        }
        // A budget past the ceiling is what `load` refuses.
        let huge = cpu_served_context(&B8, 8 << 30, DType::F32);
        assert!(cpu_memory_bytes(1_158_654_496, &B8, huge, DType::F32) > WASM32_MEMORY_BYTES);
    }

    #[test]
    fn a_smaller_cpu_cache_type_serves_more_context_in_the_same_budget() {
        let b = DEFAULT_CPU_KV_BUDGET_BYTES;
        // Bonsai 1.7B: 8 KV heads × 128 → f32 4096 B, f16 2048 B, q8_0 4 · 8 · 34 = 1088 B per row.
        assert_eq!(kv_bytes_per_token_as(&B17, DType::Q8_0), 2 * 28 * 1088);
        assert_eq!(cpu_served_context(&B17, b, DType::F16), 4_608);
        assert_eq!(cpu_served_context(&B17, b, DType::Q8_0), (b / (2 * 28 * 1088)) as usize / CONTEXT_STEP * CONTEXT_STEP);
        assert!(cpu_served_context(&B17, b, DType::Q8_0) > 3 * cpu_served_context(&B17, b, DType::F32));
        let ctx = 1000;
        assert!(cpu_memory_bytes(0, &B17, ctx, DType::Q8_0) < cpu_memory_bytes(0, &B17, ctx, DType::F32));
    }

    #[test]
    fn regression_a_recurrent_layer_is_planned_as_its_memory_not_as_kv() {
        // regression: only a K/V cache for every layer could be planned.
        // Qwen3.5-0.8B's shape: 6 of 24 layers have K/V, the other 18 a fixed memory.
        let (kv, memory) = (KvShape { n_layer: 6, n_head_kv: 2, head_dim: 256, values: KvValues::Separate, trained_ctx: 262_144 }, 20 << 20);
        let shape = SequenceShape { kv, recurrent_bytes: memory };
        let budget = DEFAULT_CPU_KV_BUDGET_BYTES;
        let ctx = shape.cpu_served_context(budget, DType::F32);
        assert_eq!(ctx, 20_992, "21_760 without the memory");
        assert_eq!(ctx, cpu_served_context(&kv, budget - memory, DType::F32));
        assert_eq!(shape.cpu_memory_bytes(7, ctx, DType::F32), cpu_memory_bytes(7, &kv, ctx, DType::F32) + memory);
        assert_eq!(shape.cpu_served_context(memory / 2, DType::F32), 1, "a budget under the memory alone");
        // Every layer with K/V: the plan of the shape alone.
        assert_eq!(SequenceShape::from(B4).cpu_served_context(budget, DType::F32), cpu_served_context(&B4, budget, DType::F32));
    }

    #[test]
    fn cpu_memory_ceiling_is_half_the_device_capped_at_wasm32() {
        assert_eq!(cpu_memory_ceiling(None), 1 << 30);
        assert_eq!(cpu_memory_ceiling(Some(0)), 1 << 30);
        assert_eq!(cpu_memory_ceiling(Some(8 << 30)), 4 << 30);
        assert_eq!(cpu_memory_ceiling(Some(32 << 30)), WASM32_MEMORY_BYTES);
        // The desktop assumption is exactly the size whose share is wasm32's cap.
        assert_eq!(cpu_memory_ceiling(Some(ASSUMED_DESKTOP_MEMORY_BYTES)), WASM32_MEMORY_BYTES);
        // Bonsai 1.7B fits the conservative default; 4B needs a device that says more.
        let b = DEFAULT_CPU_KV_BUDGET_BYTES;
        assert!(cpu_memory_bytes(248_302_272, &B17, cpu_served_context(&B17, b, DType::F32), DType::F32) <= cpu_memory_ceiling(None));
        assert!(cpu_memory_bytes(572_270_624, &B4, cpu_served_context(&B4, b, DType::F32), DType::F32) > cpu_memory_ceiling(None));
    }

    #[test]
    fn buffer_limit_is_the_min_of_known_limits() {
        assert_eq!(kv_buffer_limit(Some(256 << 20), Some(1 << 30)), 256 << 20);
        assert_eq!(kv_buffer_limit(Some(1 << 30), Some(256 << 20)), 256 << 20);
        assert_eq!(kv_buffer_limit(Some(512), None), 512);
        assert_eq!(kv_buffer_limit(None, Some(512)), 512);
        assert_eq!(kv_buffer_limit(Some(0), None), WEBGPU_MIN_BINDING_BYTES);
        assert_eq!(kv_buffer_limit(None, None), WEBGPU_MIN_BINDING_BYTES);
    }
}
