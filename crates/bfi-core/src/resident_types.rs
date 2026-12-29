//! The weight types the GPU-resident path (`crate::resident`) runs. Plain data in every
//! build, so a host without the `webgpu` feature can still name them.

use bfi_gguf::{TYPE_F16, TYPE_F32, TYPE_Q1_0, TYPE_Q8_0};

/// Weight types the resident path multiplies and gathers in packed form.
/// Adding one = one row here + one `gemm_*` / `rows_*` kernel pair in
/// `crate::kernels` + one arm in `resident/ops.rs`.
pub const RESIDENT_WEIGHT_TYPES: &[u32] = &[
    TYPE_Q1_0, TYPE_Q8_0, TYPE_F16, TYPE_F32,
    #[cfg(not(target_family = "wasm"))]
    bfi_gguf::TYPE_Q4_K,
    #[cfg(not(target_family = "wasm"))]
    bfi_gguf::TYPE_Q6_K,
];

pub fn resident_supports(ggml_type: u32) -> bool {
    RESIDENT_WEIGHT_TYPES.contains(&ggml_type)
}
