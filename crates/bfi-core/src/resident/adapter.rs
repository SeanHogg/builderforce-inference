//! Which GPU the engine runs on: what names it to the user, keys anything measured on it,
//! and tells a real GPU from a software one.

/// What kind of device an adapter is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterKind {
    /// Has memory of its own.
    Discrete,
    /// Shares the system's RAM.
    Integrated,
    /// A virtual machine's share of a GPU.
    Virtual,
    /// Runs shaders on the CPU (lavapipe, SwiftShader).
    Software,
    Other,
}

impl AdapterKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Discrete => "discrete",
            Self::Integrated => "integrated",
            Self::Virtual => "virtual",
            Self::Software => "software",
            Self::Other => "other",
        }
    }
}

/// An adapter as its driver reports it. Two equal identities run the same driver on the
/// same model of GPU (not necessarily the same card).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterIdentity {
    pub name: String,
    pub kind: AdapterKind,
    /// PCI ids where the API has them, else 0 (Metal).
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver: String,
    /// The driver's version, in its own words; empty where the API gives none (Metal).
    pub driver_version: String,
    /// The graphics API: `vulkan` or `metal`.
    pub backend: &'static str,
}

impl AdapterIdentity {
    pub fn is_software(&self) -> bool {
        self.kind == AdapterKind::Software
    }
}

impl From<wgpu::DeviceType> for AdapterKind {
    fn from(t: wgpu::DeviceType) -> Self {
        match t {
            wgpu::DeviceType::DiscreteGpu => Self::Discrete,
            wgpu::DeviceType::IntegratedGpu => Self::Integrated,
            wgpu::DeviceType::VirtualGpu => Self::Virtual,
            wgpu::DeviceType::Cpu => Self::Software,
            wgpu::DeviceType::Other => Self::Other,
        }
    }
}

impl From<wgpu::AdapterInfo> for AdapterIdentity {
    fn from(i: wgpu::AdapterInfo) -> Self {
        Self {
            name: i.name,
            kind: i.device_type.into(),
            vendor_id: i.vendor,
            device_id: i.device,
            driver: i.driver,
            driver_version: i.driver_info,
            backend: i.backend.to_str(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::{device, native_adapter, native_backend, open_native};

    fn info(name: &str, device_type: wgpu::DeviceType) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: name.into(),
            vendor: 0x1002,
            device: 0x1681,
            device_type,
            device_pci_bus_id: String::new(),
            driver: "AMD proprietary driver".into(),
            driver_info: "25.10.2".into(),
            backend: wgpu::Backend::Vulkan,
            subgroup_min_size: 32,
            subgroup_max_size: 64,
            transient_saves_memory: false,
        }
    }

    #[test]
    fn an_identity_keeps_what_the_driver_reports() {
        let a = AdapterIdentity::from(info("AMD Radeon(TM) Graphics", wgpu::DeviceType::IntegratedGpu));
        assert_eq!((a.name.as_str(), a.kind), ("AMD Radeon(TM) Graphics", AdapterKind::Integrated));
        assert_eq!((a.vendor_id, a.device_id, a.backend), (0x1002, 0x1681, "vulkan"));
        assert_eq!((a.driver.as_str(), a.driver_version.as_str()), ("AMD proprietary driver", "25.10.2"));
        assert!(!a.is_software());
    }

    #[test]
    fn only_a_cpu_adapter_is_software() {
        use wgpu::DeviceType::*;
        for (t, software) in [(DiscreteGpu, false), (IntegratedGpu, false), (VirtualGpu, false), (Other, false), (Cpu, true)] {
            assert_eq!(AdapterIdentity::from(info("x", t)).is_software(), software, "{t:?}");
        }
    }

    #[test]
    fn the_probe_names_the_adapter_that_opens() {
        if crate::gpu_or_skip(open_native(), "the adapter identity test").is_none() {
            return;
        }
        let opened = native_adapter().expect("the device is open");
        eprintln!("adapter {opened:?}");
        assert!(!opened.name.is_empty());
        assert_eq!(opened.backend, native_backend().to_str());
        let (_, probed) = device::probe_adapter().expect("an adapter");
        assert_eq!(probed, opened);
        if opened.name.contains("llvmpipe") {
            assert!(opened.is_software(), "lavapipe is a software adapter");
        }
    }
}
