//! Tensor + Backend trait; CPU reference kernels for bfi.
//!
//! - [`Backend`] / [`CpuBackend`] / [`GpuBackend`]: synchronous, host tensors (native `bfi`).
//! - `kernels` (feature `cube`): `#[cube]` kernels shared by every CubeCL runtime.
//! - `resident` (feature `webgpu`): device-resident tensors with async readback, for
//!   `BfiEngine` on a GPU: WebGPU in a browser (`bfi-web`), native wgpu in Node (`bfi-node`).

mod backend;
mod compose;
mod cpu;
mod dtype;
mod error;
mod gpu;
#[cfg(not(target_arch = "wasm32"))]
mod host;
mod interleaved;
#[cfg(feature = "cube")]
pub mod kernels;
mod par;
mod rope;
mod scratch;
mod selection;
#[cfg(not(target_arch = "wasm32"))]
mod team;
mod simd;
#[cfg(feature = "webgpu")]
pub mod resident;
mod resident_types;
mod tensor;
mod zeroed;

pub use backend::{
    device_available, open_backend, select_backend_from, Backend, DeviceKind, GatedDeltaParams, KeyWindow, RopeParams,
    DEVICE_PROBE_ORDER,
};
pub use cpu::{activation_block, decode_step_report, row_gemv, unpacked_kv_bytes, CpuBackend};
pub use dtype::DType;
pub use error::CoreError;
pub use gpu::GpuBackend;
pub use interleaved::Interleaved;
pub use rope::RopePairs;
pub use selection::{check_backend_env, device_from_env, fastest_from_env, select_device_from, DeviceChoice};
#[cfg(not(target_arch = "wasm32"))]
pub use host::{available_memory_bytes, cpu_load, cpu_name, memory_budget_bytes, total_memory_bytes};
#[cfg(not(target_arch = "wasm32"))]
pub use par::init_global_pool_with_hint;
pub use par::{
    choose_threads, current_threads, empty_region, for_each_chunk_at_load, for_each_part_step, for_each_row_step, in_step, init_global_pool,
    with_sequential, zip_map_step, MAX_OVERSUBSCRIBE,
};
pub use resident_types::{resident_supports, RESIDENT_WEIGHT_TYPES};
pub use scratch::reused;
pub use simd::prefill::prefill_groups;
pub use simd::{level as simd_level, SimdLevel};
pub use tensor::{Pin, Storage, Tensor};
pub use zeroed::{copied, zeroed_vec, NoMemory};

/// `max_i |got - ref| / max(1e-6, max_i |ref|)` (`INFINITY` for mismatched or empty
/// slices): how the GPU GEMVs are held to the CPU (PRD M1: ≤ 1e-3).
pub fn max_rel_err(got: &[f32], reference: &[f32]) -> f32 {
    if got.len() != reference.len() || got.is_empty() {
        return f32::INFINITY;
    }
    let scale = reference.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    got.iter().zip(reference).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / scale
}

/// The message a caught panic carried.
pub fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    let text = panic.downcast_ref::<&str>().map(|s| s.to_string());
    text.or_else(|| panic.downcast_ref::<String>().cloned()).unwrap_or_else(|| "unknown panic".into())
}

/// Whether a run demands a real GPU (`BFI_REQUIRE_GPU` set). GPU tests skip when
/// no device enumerates, so a CI or bench run on a GPU machine sets this to turn "no device"
/// into a failure instead of a pass that never touched the GPU.
pub fn gpu_required() -> bool {
    std::env::var_os("BFI_REQUIRE_GPU").is_some()
}

/// A test that skips itself says so on stdout: `SKIPPED <test>: <why>`, which
/// scripts/cargo-test-at-least.sh counts. The harness still calls it passed.
pub fn skip_test(why: &str) {
    println!("SKIPPED {}: {why}", std::thread::current().name().unwrap_or("a test"));
}

/// The skip gate every GPU test shares: `Some` passes through, `None` skips by name — or
/// panics when [`gpu_required`].
pub fn gpu_or_skip<T>(found: Option<T>, what: &str) -> Option<T> {
    if found.is_none() {
        assert!(!gpu_required(), "BFI_REQUIRE_GPU is set but no GPU device opened for {what}");
        skip_test(&format!("no GPU device opened for {what}"));
    }
    found
}
