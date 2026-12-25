//! Structured local telemetry for tenant requests, shared by streaming and buffered generation.
//! No prompts, output text, local paths or engine error details enter these events.
use std::time::Duration;

use bfi_runtime::serve_metrics::{
    timings_json, GenerationClock, GenerationTiming, SERVE_ENGINE, SERVE_HOST,
};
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
    load_ms: f64,
    run: &GenerationTiming,
    resident_bytes: u64,
    error: Option<&str>,
) -> Value {
    let mut attrs = timings_json(load_ms, run);
    attrs["engine"] = json!(SERVE_ENGINE);
    attrs["host"] = json!(SERVE_HOST);
    attrs["residentBytes"] = json!(resident_bytes);
    let mut span = json!({
        "kind": "own_model.serve", "traceId": trace, "spanId": format!("{:016x}", rand::random::<u64>()),
        "model": model, "durationMs": (load_ms + run.total_secs * 1000.0).round() as u64, "attributes": attrs
    });
    if let Some(code) = error {
        span["error"] = json!(code);
    }
    span
}

pub(super) fn load_failed(trace: &str, model: &str, elapsed: Duration) {
    let span = event(
        trace,
        model,
        elapsed.as_secs_f64() * 1000.0,
        &GenerationTiming::default(),
        0,
        Some("load_failed"),
    );
    eprintln!("{span}");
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
                let timing = clock.stop(0, 0, 0, self.engine.forwarded_tokens());
                let span = event(
                    trace,
                    &self.name,
                    load_ms,
                    &timing,
                    self.engine.resident_bytes(),
                    Some("generation_failed"),
                );
                eprintln!("{span}");
            }
            return Err(error.into());
        }
        let mut usage = self.engine.usage();
        let timing = clock.stop(
            usage.prompt_tokens,
            usage.completion_tokens,
            self.engine.unforwarded_tokens(),
            self.engine.forwarded_tokens(),
        );
        if let Some(trace) = &self.trace_id {
            let span = event(
                trace,
                &self.name,
                load_ms,
                &timing,
                self.engine.resident_bytes(),
                None,
            );
            eprintln!("{span}");
        }
        self.unreported_load_ms = 0.0;
        usage.timings = Some(Timings {
            load_ms,
            run: timing,
        });
        Ok((out?, usage))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_serve_events_share_the_journey_and_keep_errors_distinct() {
        let trace = "abcdef0123456789abcdef0123456789";
        let run = GenerationTiming {
            total_secs: 0.125,
            first_token_ms: Some(3.0),
            ..Default::default()
        };
        let ok = event(trace, "tenant/a", 4.0, &run, 123, None);
        let failed = event(trace, "tenant/a", 0.0, &run, 123, Some("generation_failed"));
        assert_eq!(ok["kind"], "own_model.serve");
        assert_eq!(ok["traceId"], trace);
        assert_eq!(failed["traceId"], trace);
        assert_eq!(ok["durationMs"], 129);
        assert_eq!(ok["attributes"]["residentBytes"], 123);
        assert!(ok.get("error").is_none());
        assert_eq!(failed["error"], "generation_failed");
        assert_ne!(ok["spanId"], failed["spanId"]);
    }
}
