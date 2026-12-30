//! Which GPU backends this build can open: the compiled-feature + live-device probe
//! and the CubeCL client for a kind (moved out of gpu.rs).

#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
))]
use std::sync::OnceLock;

#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
))]
use cubecl::prelude::Runtime;

#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
))]
use super::CubeClient;
use crate::backend_choice::DeviceKind;

/// Compiled-feature + live-device probe. Cached per kind.
pub(crate) fn probe(kind: DeviceKind) -> bool {
    match kind {
        DeviceKind::Cpu => true,
        DeviceKind::Cuda => {
            #[cfg(feature = "cuda")]
            {
                static V: OnceLock<bool> = OnceLock::new();
                *V.get_or_init(probe_cuda)
            }
            #[cfg(not(feature = "cuda"))]
            {
                false
            }
        }
        DeviceKind::Rocm => {
            #[cfg(feature = "rocm")]
            {
                static V: OnceLock<bool> = OnceLock::new();
                *V.get_or_init(probe_hip)
            }
            #[cfg(not(feature = "rocm"))]
            {
                false
            }
        }
        DeviceKind::Metal => {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            {
                static V: OnceLock<bool> = OnceLock::new();
                *V.get_or_init(probe_wgpu)
            }
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            {
                false
            }
        }
        DeviceKind::Vulkan => {
            #[cfg(all(feature = "vulkan", not(target_os = "macos")))]
            {
                static V: OnceLock<bool> = OnceLock::new();
                *V.get_or_init(probe_wgpu)
            }
            #[cfg(not(all(feature = "vulkan", not(target_os = "macos"))))]
            {
                false
            }
        }
    }
}

#[cfg(feature = "cuda")]
fn probe_cuda() -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let device = cubecl::cuda::CudaDevice::new(0);
        let client = cubecl::cuda::CudaRuntime::client(&device);
        let _ = client.empty(4);
        true
    }))
    .unwrap_or(false)
}

#[cfg(feature = "rocm")]
fn probe_hip() -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let device = cubecl::hip::HipDevice::new(0);
        let client = cubecl::hip::HipRuntime::client(&device);
        let _ = client.empty(4);
        true
    }))
    .unwrap_or(false)
}

/// Whether the GPU-resident path (`crate::resident`) can serve `kind`, asked of the adapter
/// without opening a device. `None` when `kind` is not its GPU, or this build has no such path.
pub(crate) fn probe_resident(kind: DeviceKind) -> Option<Result<(), String>> {
    #[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
    if kind == RESIDENT_KIND {
        return Some(crate::resident::probe_native().map(drop));
    }
    let _ = kind;
    None
}

/// The one graphics API CubeCL opens natively (`resident::native_backend`).
#[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
const RESIDENT_KIND: DeviceKind = if cfg!(target_os = "macos") { DeviceKind::Metal } else { DeviceKind::Vulkan };

/// With `webgpu` on, the resident path's process-wide device (`resident::open_native`,
/// CubeCL's `init_setup`) must register `DefaultDevice` before any lazy client here, or
/// its registration would collide with this one; it is opened first, and its failure is
/// this backend's.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn default_wgpu_ready() -> bool {
    #[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
    return crate::resident::native_limits().is_some();
    #[cfg(not(all(feature = "webgpu", not(target_family = "wasm"))))]
    true
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn probe_wgpu() -> bool {
    if !default_wgpu_ready() {
        return false;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let device = cubecl::wgpu::WgpuDevice::DefaultDevice;
        let client = cubecl::wgpu::WgpuRuntime::client(&device);
        let _ = client.empty(4);
        true
    }))
    .unwrap_or(false)
}

#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
))]
pub(super) fn open_client(kind: DeviceKind) -> Option<CubeClient> {
    match kind {
        DeviceKind::Cuda => {
            #[cfg(feature = "cuda")]
            {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let device = cubecl::cuda::CudaDevice::new(0);
                    CubeClient::Cuda(cubecl::cuda::CudaRuntime::client(&device))
                }))
                .ok()
            }
            #[cfg(not(feature = "cuda"))]
            None
        }
        DeviceKind::Rocm => {
            #[cfg(feature = "rocm")]
            {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let device = cubecl::hip::HipDevice::new(0);
                    CubeClient::Hip(cubecl::hip::HipRuntime::client(&device))
                }))
                .ok()
            }
            #[cfg(not(feature = "rocm"))]
            None
        }
        DeviceKind::Metal | DeviceKind::Vulkan => {
            #[cfg(any(feature = "vulkan", feature = "metal"))]
            {
                if !default_wgpu_ready() {
                    return None;
                }
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let device = cubecl::wgpu::WgpuDevice::DefaultDevice;
                    CubeClient::Wgpu(cubecl::wgpu::WgpuRuntime::client(&device))
                }))
                .ok()
            }
            #[cfg(not(any(feature = "vulkan", feature = "metal")))]
            None
        }
        DeviceKind::Cpu => None,
    }
}
