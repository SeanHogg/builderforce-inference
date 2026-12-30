//! Structured local telemetry for tenant requests, shared by streaming and buffered generation.
//! No prompts, output text, local paths or engine error details enter these events.
use std::time::Duration;

use bfi_runtime::serve_metrics::{GenerationClock, RunDevice, SERVE_ENGINE, SERVE_HOST};
use bfi_runtime::DeviceUsage;
use serde_json::{json, Value};

use super::{ApiError, Loaded};
use crate::engine_port::ServeEngine;
use crate::streaming::{Timings, Usage};

pub(super) fn new_trace() -> String {
    format!("{:032x}", rand::random::<u128>())
}

fn event(
    trace: &str,
    model: &str,
    timings: &Timings,
    resident_bytes: u64,
    error: Option<&str>,
) -> Value {
    let mut attrs = timings.json();
    attrs["engine"] = json!(SERVE_ENGINE);
    attrs["host"] = json!(SERVE_HOST);
    attrs["residentBytes"] = json!(resident_bytes);
    let mut span = json!({
        "kind": "own_model.serve", "traceId": trace, "spanId": format!("{:016x}", rand::random::<u64>()),
        "model": model, "durationMs": (timings.load_ms + timings.run.total_secs * 1000.0).round() as u64, "attributes": attrs
    });
    if let Some(code) = error {
        span["error"] = json!(code);
    }
    span
}

/// No engine came of the load, so the device keys are null.
pub(super) fn load_failed(trace: &str, model: &str, elapsed: Duration) {
    let timings = Timings { load_ms: elapsed.as_secs_f64() * 1000.0, ..Timings::default() };
    eprintln!("{}", event(trace, model, &timings, 0, Some("load_failed")));
}

impl Loaded {
    pub(crate) fn timed<T>(
        &mut self,
        run: impl FnOnce(&mut dyn ServeEngine, &mut GenerationClock) -> anyhow::Result<T>,
    ) -> Result<(T, Usage), ApiError> {
        let load_ms = self.unreported_load_ms;
        let mut clock = GenerationClock::start(self.engine.forwarded_tokens());
        let out = run(self.engine.as_mut(), &mut clock);
        if let Err(error) = out {
            if let Some(trace) = &self.trace_id {
                let run = clock.stop(0, 0, 0, self.engine.forwarded_tokens());
                // The engine's last usage may be an earlier run's: not this one's.
                let device = RunDevice::new(self.engine.device_report(), DeviceUsage::default());
                let timings = Timings { load_ms, run, device };
                eprintln!("{}", event(trace, &self.name, &timings, self.engine.resident_bytes(), Some("generation_failed")));
            }
            return Err(error.into());
        }
        let mut usage = self.engine.usage();
        let run = clock.stop(
            usage.prompt_tokens,
            usage.completion_tokens,
            self.engine.unforwarded_tokens(),
            self.engine.forwarded_tokens(),
        );
        let device = RunDevice::new(self.engine.device_report(), self.engine.last_device_usage());
        let timings = Timings { load_ms, run, device };
        if let Some(trace) = &self.trace_id {
            eprintln!("{}", event(trace, &self.name, &timings, self.engine.resident_bytes(), None));
        }
        self.unreported_load_ms = 0.0;
        usage.timings = Some(timings);
        Ok((out?, usage))
    }
}

#[cfg(test)]
mod tests {
    use bfi_runtime::serve_metrics::GenerationTiming;
    use bfi_runtime::DeviceReport;

    use super::*;

    #[test]
    fn regression_serve_events_share_the_journey_and_keep_errors_distinct() {
        let trace = "abcdef0123456789abcdef0123456789";
        let run = GenerationTiming {
            total_secs: 0.125,
            first_token_ms: Some(3.0),
            ..Default::default()
        };
        let timings = Timings { load_ms: 4.0, run, device: RunDevice::default() };
        let ok = event(trace, "tenant/a", &timings, 123, None);
        let failed = event(trace, "tenant/a", &Timings { load_ms: 0.0, ..timings }, 123, Some("generation_failed"));
        assert_eq!(ok["kind"], "own_model.serve");
        assert_eq!(ok["traceId"], trace);
        assert_eq!(failed["traceId"], trace);
        assert_eq!(ok["durationMs"], 129);
        assert_eq!(ok["attributes"]["residentBytes"], 123);
        assert!(ok.get("error").is_none());
        assert_eq!(failed["error"], "generation_failed");
        assert_ne!(ok["spanId"], failed["spanId"]);
    }

    #[test]
    fn regression_a_serve_event_carries_the_device_keys_null_when_not_measured() {
        let report = DeviceReport { device: "vulkan".into(), adapter: None, reason: None, features: Vec::new() };
        let usage = DeviceUsage { gpu_busy_ms: Some(2.5), gpu_peak_bytes: Some(4096) };
        let measured = Timings { device: RunDevice::new(&report, usage), ..Timings::default() };
        for (timings, device, busy, peak) in [
            (measured, json!("vulkan"), json!(2.5), json!(4096)),
            (Timings::default(), Value::Null, Value::Null, Value::Null),
        ] {
            let span = event("t", "tenant/a", &timings, 1, None);
            let attrs = span["attributes"].as_object().unwrap();
            assert_eq!((attrs.get("device"), attrs.get("gpuBusyMs"), attrs.get("gpuPeakBytes")), (Some(&device), Some(&busy), Some(&peak)), "{span}");
        }
    }
}
