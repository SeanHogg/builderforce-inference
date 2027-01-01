//! Structured local telemetry for tenant requests, shared by streaming and buffered generation.
//! No prompts, output text, local paths or engine error details enter these events.
use std::cell::Cell;
use std::time::{Duration, Instant};

use bfi_runtime::serve_metrics::{GenerationClock, RunDevice, SERVE_ENGINE, SERVE_HOST};
use bfi_runtime::DeviceUsage;
use serde_json::{json, Value};

use super::{ApiError, Loaded};
use crate::engine_port::ServeEngine;
use crate::streaming::{Timings, Usage};

thread_local! {
    /// The wait for the engine the request on this thread paid at the lock, recorded by
    /// [`EngineWait`]: taken once, by the generation (or the failed load) that reports it
    /// as `queueMs`.
    static ENGINE_WAIT_MS: Cell<Option<f64>> = Cell::new(None);
}

/// Records the wait for the engine lock when `with_loaded` acquires it, and clears it when
/// dropped: a request answered without a generation (an embedding) leaves nothing behind
/// for a later request on this thread to misreport.
pub(super) struct EngineWait;

impl EngineWait {
    /// The wait is over: the lock is held. `since` is just before its acquisition.
    pub(super) fn acquired(since: Instant) -> Self {
        ENGINE_WAIT_MS.with(|wait| wait.set(Some(since.elapsed().as_secs_f64() * 1e3)));
        Self
    }

    /// The recorded wait, once.
    fn take() -> Option<f64> {
        ENGINE_WAIT_MS.with(|wait| wait.take())
    }
}

impl Drop for EngineWait {
    fn drop(&mut self) {
        let _ = Self::take();
    }
}

/// The held-memory keys of a span: `residentBytes` keeps its meaning (weights + prefix
/// cache); `heldBytes` is the engine's full held memory ([`ServeEngine::held_bytes`]:
/// weights + prefix cache + draft), so `draftBytes` is what the draft holds.
#[derive(Debug, Clone, Copy, Default)]
struct Memory {
    resident_bytes: u64,
    held_bytes: u64,
}

impl Memory {
    fn of(engine: &dyn ServeEngine) -> Self {
        Self { resident_bytes: engine.resident_bytes(), held_bytes: engine.held_bytes() }
    }

    fn draft_bytes(&self) -> u64 {
        self.held_bytes.saturating_sub(self.resident_bytes)
    }
}

pub(super) fn new_trace() -> String {
    format!("{:032x}", rand::random::<u128>())
}

fn event(trace: &str, model: &str, timings: &Timings, memory: Memory, error: Option<&str>) -> Value {
    let mut attrs = timings.json();
    attrs["engine"] = json!(SERVE_ENGINE);
    attrs["host"] = json!(SERVE_HOST);
    attrs["residentBytes"] = json!(memory.resident_bytes);
    attrs["heldBytes"] = json!(memory.held_bytes);
    attrs["draftBytes"] = json!(memory.draft_bytes());
    let mut span = json!({
        "kind": "own_model.serve", "traceId": trace, "spanId": format!("{:016x}", rand::random::<u64>()),
        "model": model, "durationMs": (timings.load_ms + timings.run.total_secs * 1000.0).round() as u64, "attributes": attrs
    });
    if let Some(code) = error {
        span["error"] = json!(code);
    }
    span
}

/// No engine came of the load, so the device keys are null and the held-memory keys 0.
pub(super) fn load_failed(trace: &str, model: &str, elapsed: Duration) {
    let timings = Timings { load_ms: elapsed.as_secs_f64() * 1000.0, queue_ms: EngineWait::take(), ..Timings::default() };
    eprintln!("{}", event(trace, model, &timings, Memory::default(), Some("load_failed")));
}

impl Loaded {
    pub(crate) fn timed<T>(
        &mut self,
        run: impl FnOnce(&mut dyn ServeEngine, &mut GenerationClock) -> anyhow::Result<T>,
    ) -> Result<(T, Usage), ApiError> {
        let load_ms = self.unreported_load_ms;
        let queue_ms = EngineWait::take();
        let mut clock = GenerationClock::start(self.engine.forwarded_tokens());
        let out = run(self.engine.as_mut(), &mut clock);
        if let Err(error) = out {
            if let Some(trace) = &self.trace_id {
                let run = clock.stop(0, 0, 0, self.engine.forwarded_tokens());
                // The engine's last usage may be an earlier run's: not this one's. The
                // prompt split is not this one's either, so its keys stay out.
                let device = RunDevice::new(self.engine.device_report(), DeviceUsage::default());
                let timings = Timings { load_ms, run, device, queue_ms, ..Timings::default() };
                eprintln!("{}", event(trace, &self.name, &timings, Memory::of(self.engine.as_ref()), Some("generation_failed")));
            }
            return Err(error.into());
        }
        let mut usage = self.engine.usage();
        let forwarded_after = self.engine.forwarded_tokens();
        let run = clock.stop(
            usage.prompt_tokens,
            usage.completion_tokens,
            self.engine.unforwarded_tokens(),
            forwarded_after,
        );
        let device = RunDevice::new(self.engine.device_report(), self.engine.last_device_usage());
        let timings = Timings { load_ms, run, device, queue_ms, forwarded_prompt_tokens: Some(clock.forwarded(forwarded_after)) };
        if let Some(trace) = &self.trace_id {
            eprintln!("{}", event(trace, &self.name, &timings, Memory::of(self.engine.as_ref()), None));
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
        let memory = Memory { resident_bytes: 123, held_bytes: 200 };
        let timings = Timings { load_ms: 4.0, run, device: RunDevice::default(), queue_ms: Some(1.5), forwarded_prompt_tokens: None };
        let ok = event(trace, "tenant/a", &timings, memory, None);
        let failed = event(trace, "tenant/a", &Timings { load_ms: 0.0, ..timings }, memory, Some("generation_failed"));
        assert_eq!(ok["kind"], "own_model.serve");
        assert_eq!(ok["traceId"], trace);
        assert_eq!(failed["traceId"], trace);
        assert_eq!(ok["durationMs"], 129);
        assert_eq!(ok["attributes"]["residentBytes"], 123);
        assert_eq!(ok["attributes"]["heldBytes"], 200);
        assert_eq!(ok["attributes"]["draftBytes"], 77, "held beyond resident is the draft's");
        assert_eq!(ok["attributes"]["queueMs"], 1.5);
        assert!(ok["attributes"].get("forwardedPromptTokens").is_none(), "not counted: left out, {ok}");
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
            let span = event("t", "tenant/a", &timings, Memory::default(), None);
            let attrs = span["attributes"].as_object().unwrap();
            assert_eq!((attrs.get("device"), attrs.get("gpuBusyMs"), attrs.get("gpuPeakBytes")), (Some(&device), Some(&busy), Some(&peak)), "{span}");
        }
    }

    #[test]
    fn regression_the_engine_wait_is_reported_once_and_never_leaks_to_another_request() {
        let _wait = EngineWait::acquired(Instant::now());
        let taken = EngineWait::take().expect("the wait was recorded");
        assert!(taken >= 0.0, "{taken}");
        assert_eq!(EngineWait::take(), None, "reported once");
        ENGINE_WAIT_MS.with(|wait| wait.set(Some(9.0)));
        drop(_wait);
        assert_eq!(EngineWait::take(), None, "an unreported wait is cleared, not left for the next request");
    }
}
