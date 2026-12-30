//! Which device a model runs on, from `BFI_BACKEND`: a host-tensor [`Backend`], or the
//! GPU-resident path (feature `webgpu`, native), which is not one.
//!
//! The resident path runs only when its GPU is asked for by name, or when `fastest` asks for a
//! measurement and the GPU wins it. The automatic choice is [`select_backend_from`]'s, and
//! touches no adapter in a build whose only GPU feature is `webgpu`.

use crate::backend_choice::{env_request, known_kind, named_backend, requested_name, select_backend_from, unavailable};
use crate::gpu::probe_resident;
use crate::{Backend, CoreError, DeviceKind};

pub enum DeviceChoice {
    /// Tensors in host memory, each operation the backend's.
    Host(Box<dyn Backend>),
    /// Weights, activations and KV on this GPU (`crate::resident`). Its adapter answered; the
    /// device is not open yet.
    Resident(DeviceKind),
    /// The CPU or the resident path, whichever a measurement of the model finds faster. No
    /// adapter was asked yet: without a usable GPU this is the CPU, never an error.
    Fastest,
}

/// The `BFI_BACKEND` value that asks for a measurement.
const FASTEST: &str = "fastest";

fn asks_for_fastest(requested: Option<&str>) -> bool {
    requested_name(requested).is_some_and(|name| name.eq_ignore_ascii_case(FASTEST))
}

/// Whether `BFI_BACKEND` asks for [`DeviceChoice::Fastest`].
pub fn fastest_from_env() -> bool {
    asks_for_fastest(env_request().as_deref())
}

/// The device `requested` names, or the automatic choice for `None`, "" and "auto". Where the
/// resident path has the named GPU it is that path, never the per-operation backend. A name that
/// cannot be honoured is an error, as in [`select_backend_from`].
pub fn select_device_from(requested: Option<&str>) -> Result<DeviceChoice, CoreError> {
    match named_device(requested)? {
        Some(named) => Ok(named),
        None => select_backend_from(None).map(DeviceChoice::Host),
    }
}

/// [`select_device_from`] the `BFI_BACKEND` environment variable.
pub fn device_from_env() -> Result<DeviceChoice, CoreError> {
    select_device_from(env_request().as_deref())
}

/// Whether [`device_from_env`] can do what `BFI_BACKEND` asks, for a server to check when it
/// starts. The automatic choice and `fastest` always can, so no device is opened for them.
pub fn check_backend_env() -> Result<(), CoreError> {
    named_device(env_request().as_deref()).map(drop)
}

/// The device `requested` names; `None` when the choice is automatic.
fn named_device(requested: Option<&str>) -> Result<Option<DeviceChoice>, CoreError> {
    if asks_for_fastest(requested) {
        return Ok(Some(DeviceChoice::Fastest));
    }
    if let Some(name) = requested_name(requested) {
        let kind = known_kind(name)?;
        if let Some(adapter) = probe_resident(kind) {
            return adapter.map(|()| Some(DeviceChoice::Resident(kind))).map_err(|why| unavailable(name, why));
        }
    }
    Ok(named_backend(requested)?.map(DeviceChoice::Host))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host_name(choice: DeviceChoice) -> String {
        match choice {
            DeviceChoice::Host(b) => b.name().to_string(),
            DeviceChoice::Resident(kind) => panic!("{kind:?} is not a host backend"),
            DeviceChoice::Fastest => panic!("nothing asked for a measurement"),
        }
    }

    #[test]
    fn fastest_is_a_choice_of_its_own_in_every_build() {
        for requested in ["fastest", " Fastest "] {
            assert!(matches!(select_device_from(Some(requested)), Ok(DeviceChoice::Fastest)), "{requested}");
            assert!(asks_for_fastest(Some(requested)));
        }
        for requested in [None, Some(""), Some("auto"), Some("cpu"), Some("gpu"), Some("fast")] {
            assert!(!asks_for_fastest(requested), "{requested:?}");
        }
        // It names no backend.
        assert!(select_backend_from(Some("fastest")).is_err());
    }

    #[test]
    fn the_cpu_and_the_automatic_choice_are_the_backends() {
        assert_eq!(host_name(select_device_from(Some("CPU")).unwrap()), "cpu");
        let automatic = select_backend_from(None).unwrap();
        for requested in [None, Some(""), Some(" auto ")] {
            assert_eq!(host_name(select_device_from(requested).unwrap()), automatic.name());
        }
    }

    #[test]
    fn a_name_that_cannot_be_honoured_is_refused_as_a_backend_is() {
        let e = select_device_from(Some("garbage")).err().expect("no such device").to_string();
        assert!(e.starts_with("BFI_BACKEND=garbage: not a backend bfi knows; available: "), "{e}");
        if !cfg!(feature = "cuda") {
            let e = select_device_from(Some("cuda")).err().expect("not in this build").to_string();
            assert!(e.starts_with("BFI_BACKEND=cuda: not in this build"), "{e}");
        }
    }

    #[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
    #[test]
    fn regression_a_named_gpu_is_the_resident_path_and_its_absence_an_error() {
        // regression: a build with `webgpu` alone refused every GPU name.
        let gpu = if cfg!(target_os = "macos") { DeviceKind::Metal } else { DeviceKind::Vulkan };
        let there = crate::gpu_or_skip(crate::resident::probe_native().ok(), "the resident selection").is_some();
        for name in [gpu.as_str(), "gpu", "WGPU"] {
            match select_device_from(Some(name)) {
                Ok(DeviceChoice::Resident(kind)) => assert!(there && kind == gpu, "{name}: {kind:?}"),
                Ok(DeviceChoice::Host(b)) => panic!("{name} ran on {}", b.name()),
                Ok(DeviceChoice::Fastest) => panic!("{name} asked for a measurement"),
                Err(e) => assert!(!there && e.to_string().starts_with(&format!("BFI_BACKEND={name}: ")), "{e}"),
            }
        }
        if there {
            // Listed where another name is refused.
            let e = select_device_from(Some("garbage")).err().expect("no such device").to_string();
            assert!(e.contains(gpu.as_str()), "{e}");
        }
    }
}
