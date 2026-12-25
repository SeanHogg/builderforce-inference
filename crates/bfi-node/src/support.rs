//! `BfiEngine.support()` in a native process, and how the engine's backend is opened.
//!
//! The GPU facts are bfi-core's native device's — the graphics API CubeCL opens (Vulkan,
//! Metal on macOS), its limits and `shader-f16` — so the support record and the KV cache
//! a load allocates describe the same GPU. The CPU facts are the machine's: the CPU
//! kernels' SIMD level, the pool's thread count, and the RAM share the CPU backend
//! plans to use.
//!
//! The adapter is probed once per process (an adapter request can take hundreds of
//! milliseconds, and a probe runs on every picker frame and every local-first turn),
//! but the GPU's state is read live: once its device failed to open or was lost it is
//! unsupported, so the next fit lands on the CPU.

use std::sync::OnceLock;

use bfi_engine::{AdapterInfo, BackendChoice, CpuInfo, Device, EngineError, HostProfile, NoGpu, Support};
use bfi_models::kv_plan::{ASSUMED_DESKTOP_MEMORY_BYTES, DEVICE_MEMORY_SHARE_DIVISOR};

/// The machine's RAM, in bytes (`None` when the OS will not say).
fn total_memory_bytes() -> Option<u64> {
    static MEMORY: OnceLock<Option<u64>> = OnceLock::new();
    *MEMORY.get_or_init(|| {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        Some(sys.total_memory()).filter(|&m| m > 0)
    })
}

/// The CPU backend's rules here: the RAM share it plans against (an unreported RAM
/// reads as a desktop's, as the catalog's fit check assumes).
pub fn profile() -> HostProfile {
    HostProfile::native(total_memory_bytes().unwrap_or(ASSUMED_DESKTOP_MEMORY_BYTES) / DEVICE_MEMORY_SHARE_DIVISOR)
}

pub fn probe() -> Support {
    let profile = profile();
    Support {
        webgpu: probe_adapter(),
        cpu: CpuInfo {
            // bfi-core's runtime-detected kernel table (AVX2+FMA on x86_64, NEON on
            // aarch64; `BFI_SIMD=scalar` forces scalar), spread over the pool
            // `init_global_pool` sizes (physical cores, or `BFI_THREADS`).
            simd: bfi_core::simd_level() != bfi_core::SimdLevel::Scalar,
            threads: bfi_core::init_global_pool() as u32,
            kv_budget_bytes: profile.cpu_kv_budget_bytes,
            max_memory_bytes: profile.cpu_memory_cap,
            device_memory_bytes: total_memory_bytes().map(|m| m as f64),
        },
    }
}

#[cfg(feature = "webgpu")]
fn adapter_info(limits: bfi_core::resident::NativeLimits) -> AdapterInfo {
    AdapterInfo {
        supported: true,
        reason: None,
        max_buffer_bytes: limits.max_buffer_bytes as f64,
        max_binding_bytes: limits.max_binding_bytes as f64,
        f16: limits.f16,
    }
}

#[cfg(feature = "webgpu")]
fn probe_adapter() -> AdapterInfo {
    bfi_core::resident::probe_native().map_or_else(AdapterInfo::unsupported, adapter_info)
}

#[cfg(not(feature = "webgpu"))]
fn probe_adapter() -> AdapterInfo {
    AdapterInfo::unsupported(CPU_ONLY)
}

#[cfg(not(feature = "webgpu"))]
const CPU_ONLY: &str = "this bfi-node build is CPU-only";

/// Open the backend `choice` names: the GPU when an adapter exists (and CubeCL opens it),
/// else the CPU for `auto`, with the reason.
pub fn open(choice: BackendChoice) -> Result<Device, EngineError> {
    match choice.open(open_gpu) {
        Ok(Device::CpuInstead(why)) if gpu_missing() => choice.without_gpu(NoGpu::Missing(why.detail)),
        opened => opened,
    }
}

/// No GPU at all, as opposed to one that would not open.
fn gpu_missing() -> bool {
    #[cfg(feature = "webgpu")]
    return bfi_core::resident::native_adapter_missing();
    #[cfg(not(feature = "webgpu"))]
    true
}

#[cfg(feature = "webgpu")]
fn open_gpu() -> Result<Device, String> {
    use bfi_core::resident::{native_limits, open_native, probe_native};
    probe_native()?;
    // The opened device's own limits: the probe may have read its adapter's.
    match open_native().zip(native_limits()) {
        Some((gpu, limits)) => Ok(Device::Gpu { gpu, adapter: adapter_info(limits) }),
        None => Err(probe_native().err().unwrap_or_else(|| "the GPU device would not open".into())),
    }
}

#[cfg(not(feature = "webgpu"))]
fn open_gpu() -> Result<Device, String> {
    Err(CPU_ONLY.into())
}
