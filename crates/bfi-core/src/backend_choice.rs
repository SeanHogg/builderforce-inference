//! The kinds of device a host-tensor [`Backend`] can run on, and the one that runs: the first of
//! [`DEVICE_PROBE_ORDER`] that opens, or the one asked for by name (`BFI_BACKEND`).

use crate::cpu::CpuBackend;
use crate::gpu::GpuBackend;
use crate::{Backend, CoreError};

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
