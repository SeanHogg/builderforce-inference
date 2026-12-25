//! Which backend an engine runs on, chosen at `BfiEngine.create` and, under `auto`, once
//! more per file.
//!
//! - `webgpu`: the GPU-resident engine (`Qwen3Resident`) on bfi-core's wgpu runtime —
//!   the browser's WebGPU on wasm32, wgpu on Vulkan / Metal / DX12 natively; rejects
//!   `webgpu_unavailable` without an adapter.
//! - `cpu`: the host-tensor engine (`StreamLoader` → `Session`) on bfi-core's
//!   `CpuBackend` — the native `bfi`'s kernels, in wasm memory or natively.
//! - `auto` (default): the GPU when an adapter exists, else the CPU. With a GPU, a file its
//!   loader refuses by the header (its family, a tensor type) still loads on the CPU
//!   (`crate::load_auto`); the GPU stays open for the engine's next file.
//!
//! Opening the GPU is the host's (an awaited browser setup, or a native wgpu instance);
//! the host hands the opened [`Device`] to [`crate::EngineState::new`].

use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(feature = "webgpu")]
use bfi_core::resident::Gpu;

use crate::errors::{error, EngineError, Kind};
#[cfg(feature = "webgpu")]
use crate::support::AdapterInfo;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendChoice {
    Webgpu,
    Cpu,
    Auto,
}

impl BackendChoice {
    /// `create({ backend })`; absent = `auto`, anything else unknown = `invalid_request`.
    pub fn parse(raw: Option<&str>) -> Result<Self, EngineError> {
        match raw {
            None | Some("auto") => Ok(Self::Auto),
            Some("webgpu") => Ok(Self::Webgpu),
            Some("cpu") => Ok(Self::Cpu),
            Some(other) => Err(error(
                Kind::InvalidRequest,
                format!("backend must be \"webgpu\", \"cpu\" or \"auto\", got {other:?}"),
            )),
        }
    }

    /// Open what this choice names. `gpu` opens the GPU or says why not; when it panics,
    /// that is why not. `auto` then takes the CPU, `webgpu` is `webgpu_unavailable: <why>`.
    pub fn open(self, gpu: impl FnOnce() -> Result<Device, String>) -> Result<Device, EngineError> {
        if self == Self::Cpu {
            return Ok(Device::Cpu);
        }
        let opened = catch_unwind(AssertUnwindSafe(gpu))
            .unwrap_or_else(|panic| Err(format!("opening the GPU panicked: {}", bfi_core::panic_message(&*panic))));
        match opened {
            Ok(device) if self == Self::Auto => Ok(device.or_cpu()),
            Ok(device) => Ok(device),
            Err(_) if self == Self::Auto => Ok(Device::Cpu),
            Err(why) => Err(error(Kind::WebgpuUnavailable, why)),
        }
    }

    /// Resolve against whether a GPU adapter exists: `cpu` → CPU; `auto` without an
    /// adapter → CPU; `webgpu` without one → `webgpu_unavailable: <reason>`. `Ok(true)` =
    /// open the GPU.
    pub fn wants_gpu(self, adapter_supported: bool, reason: Option<&str>) -> Result<bool, EngineError> {
        match self {
            Self::Cpu => Ok(false),
            _ if adapter_supported => Ok(true),
            Self::Auto => Ok(false),
            Self::Webgpu => Err(error(Kind::WebgpuUnavailable, reason.unwrap_or("no adapter"))),
        }
    }
}

/// The backend an engine owns (a clone shares the same GPU device).
#[derive(Clone)]
pub enum Device {
    #[cfg(feature = "webgpu")]
    Gpu { gpu: Gpu, adapter: AdapterInfo },
    /// Opened by `auto`: the GPU, or the CPU for a file the GPU loader refuses.
    #[cfg(feature = "webgpu")]
    Auto { gpu: Gpu, adapter: AdapterInfo },
    Cpu,
}

impl Device {
    /// This device for an `auto` engine: a GPU gains the CPU as its second choice.
    fn or_cpu(self) -> Self {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu { gpu, adapter } => Self::Auto { gpu, adapter },
            other => other,
        }
    }

    /// Where the draft of a target running on `backend` loads: beside it. An `auto` engine
    /// does not run a CPU draft under a GPU target; the GPU refuses that draft by name.
    pub(crate) fn for_draft(&self, backend: &str) -> Self {
        match self {
            _ if backend == Self::Cpu.name() => Self::Cpu,
            #[cfg(feature = "webgpu")]
            Self::Auto { gpu, adapter } => Self::Gpu { gpu: gpu.clone(), adapter: adapter.clone() },
            other => other.clone(),
        }
    }

    /// `"webgpu"` or `"cpu"`: what the engine opened (a loaded model has its own answer).
    pub fn name(&self) -> &'static str {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu { .. } | Self::Auto { .. } => "webgpu",
            Self::Cpu => "cpu",
        }
    }

    /// Why the device is gone (a lost GPU); a CPU is never lost.
    pub fn lost(&self) -> Option<String> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu { gpu, .. } | Self::Auto { gpu, .. } => gpu.lost(),
            Self::Cpu => None,
        }
    }

    /// Return freed GPU buffers to the device; nothing to do on the CPU (dropping the
    /// model frees its memory for reuse).
    pub fn release_unused(&self) {
        #[cfg(feature = "webgpu")]
        if let Self::Gpu { gpu, .. } | Self::Auto { gpu, .. } = self {
            gpu.release_unused();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_falls_back_to_the_cpu_and_webgpu_refuses() {
        assert_eq!(BackendChoice::parse(None).unwrap(), BackendChoice::Auto);
        assert!(!BackendChoice::Auto.wants_gpu(false, None).unwrap());
        assert!(BackendChoice::Auto.wants_gpu(true, None).unwrap());
        assert!(!BackendChoice::Cpu.wants_gpu(true, None).unwrap());
        let refused = BackendChoice::Webgpu.wants_gpu(false, Some("no adapter here")).unwrap_err();
        assert_eq!(refused.to_string(), "webgpu_unavailable: no adapter here");
        assert_eq!(BackendChoice::parse(Some("tpu")).unwrap_err().kind, Kind::InvalidRequest);
    }

    #[test]
    fn regression_a_gpu_that_fails_or_panics_while_opening_is_refused_by_name_and_skipped_by_auto() {
        let fails = || Err("the driver said no".to_string());
        let panics = || -> Result<Device, String> { panic!("no server") };
        for (why, open) in [
            ("the driver said no", &fails as &dyn Fn() -> Result<Device, String>),
            ("opening the GPU panicked: no server", &panics),
        ] {
            let refused = BackendChoice::Webgpu.open(open).err().unwrap();
            assert_eq!(refused.to_string(), format!("webgpu_unavailable: {why}"));
            assert_eq!(BackendChoice::Auto.open(open).unwrap().name(), "cpu");
        }
        assert_eq!(BackendChoice::Cpu.open(|| panic!("never asked")).unwrap().name(), "cpu");
    }
}
