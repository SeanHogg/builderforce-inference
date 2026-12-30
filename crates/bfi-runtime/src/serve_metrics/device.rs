//! The device keys of the serve metrics, and the load's log lines about the device.

use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use super::round3;
use crate::{DeviceReport, DeviceUsage, Engine, Experts};

/// The device one generation ran on, and what it measured there. What was not measured is
/// `None`, never 0. `Copy`, so it rides on a served response's usage.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RunDevice {
    device: Option<&'static str>,
    gpu_busy_ms: Option<f64>,
    gpu_peak_bytes: Option<u64>,
}

impl RunDevice {
    pub fn new(report: &DeviceReport, usage: DeviceUsage) -> Self {
        Self { device: Some(interned(&report.device)), gpu_busy_ms: usage.gpu_busy_ms, gpu_peak_bytes: usage.gpu_peak_bytes }
    }

    /// `device`, `gpuBusyMs` and `gpuPeakBytes`: always there, null when not known.
    pub(super) fn insert_into(&self, out: &mut Map<String, Value>) {
        out.insert("device".into(), json!(self.device));
        out.insert("gpuBusyMs".into(), json!(self.gpu_busy_ms.map(round3)));
        out.insert("gpuPeakBytes".into(), json!(self.gpu_peak_bytes));
    }
}

/// `name` for the life of the process: kept once per device name, of which there are few.
fn interned(name: &str) -> &'static str {
    static NAMES: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut names = NAMES.lock();
    if let Some(known) = names.iter().copied().find(|known| *known == name) {
        return known;
    }
    let kept: &'static str = Box::leak(Box::<str>::from(name));
    names.push(kept);
    kept
}

/// What a host logs once a model is loaded: its device and why, each feature that was asked for
/// and is off, then where its experts are, if it has some.
pub fn load_lines(engine: &Engine) -> Vec<String> {
    let mut lines = device_lines(engine.device_report());
    lines.extend(engine.experts().map(Experts::line));
    lines
}

/// The device and why, then one line per feature that was asked for and is off.
fn device_lines(report: &DeviceReport) -> Vec<String> {
    let adapter = report.adapter.as_ref().map(|a| format!(" ({a})")).unwrap_or_default();
    let mut lines = vec![format!("device {}{adapter}{}", report.device, because(&report.reason))];
    lines.extend(report.features.iter().filter(|f| f.asked && !f.on).map(|f| format!("{} off{}", f.name, because(&f.reason))));
    lines
}

fn because(reason: &Option<String>) -> String {
    reason.as_ref().map(|r| format!(": {r}")).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FeatureState;

    fn report() -> DeviceReport {
        DeviceReport { device: "vulkan".into(), adapter: None, reason: None, features: Vec::new() }
    }

    fn keys(run: RunDevice) -> Value {
        let mut out = Map::new();
        run.insert_into(&mut out);
        Value::Object(out)
    }

    #[test]
    fn regression_what_was_not_measured_is_null_never_zero_or_left_out() {
        let null = json!({ "device": null, "gpuBusyMs": null, "gpuPeakBytes": null });
        assert_eq!(keys(RunDevice::default()), null);
        let unmeasured = RunDevice::new(&report(), DeviceUsage::default());
        assert_eq!(keys(unmeasured), json!({ "device": "vulkan", "gpuBusyMs": null, "gpuPeakBytes": null }));
        let measured = RunDevice::new(&report(), DeviceUsage { gpu_busy_ms: Some(1.23456), gpu_peak_bytes: Some(0) });
        assert_eq!(keys(measured), json!({ "device": "vulkan", "gpuBusyMs": 1.235, "gpuPeakBytes": 0 }));
    }

    #[test]
    fn a_device_name_is_kept_once() {
        let (a, b) = (interned("test-device"), interned(&String::from("test-device")));
        assert!(std::ptr::eq(a, b));
        assert_eq!((a, interned("test-device-2")), ("test-device", "test-device-2"));
    }

    #[test]
    fn regression_the_load_lines_name_the_device_and_each_asked_feature_that_is_off() {
        // regression: "speculation off: not asked for" at every ordinary load.
        assert_eq!(device_lines(&report()), ["device vulkan"]);
        let full = DeviceReport {
            adapter: Some("Radeon".into()),
            reason: Some("BFI_BACKEND".into()),
            features: vec![
                FeatureState { name: "prefix_cache", on: true, asked: true, reason: None },
                FeatureState { name: "speculation", on: false, asked: true, reason: Some("no batched verify".into()) },
                FeatureState { name: "embeddings", on: false, asked: false, reason: Some("logits only".into()) },
            ],
            ..report()
        };
        assert_eq!(device_lines(&full), ["device vulkan (Radeon): BFI_BACKEND", "speculation off: no batched verify"]);
    }
}
