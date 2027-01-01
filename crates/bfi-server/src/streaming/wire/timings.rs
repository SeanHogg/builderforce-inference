//! The serve timings every generating response carries (own-model spec §4a, the
//! `own_model.serve` stage): a `timings` object on the OpenAI and Anthropic bodies, and
//! Ollama's own nanosecond duration fields. They come from the one generation clock
//! ([`bfi_runtime::serve_metrics::GenerationClock`], the clock `bfi run --metrics-json`
//! uses), and ride on [`super::Usage`] so every closing frame and whole body gets them.
//! `queueMs` and the forwarded/cached prompt split are the server's own measures: they
//! are left out when nothing measured them, never defaulted to 0.

use bfi_runtime::serve_metrics::{served_timings_json, GenerationTiming, RunDevice};
use serde_json::{json, Value};

/// The `own_model.serve` timings of one served generation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Timings {
    /// The model load this request waited for; 0 when it was already resident.
    pub load_ms: f64,
    pub run: GenerationTiming,
    pub device: RunDevice,
    /// The wait for the engine before work started (never the load or the decode);
    /// `None` when nothing measured it — `queueMs` is left out then.
    pub queue_ms: Option<f64>,
    /// Prompt tokens the engine forwarded; the rest of `run.prompt_tokens` came from the
    /// prefix cache. `None` when nothing counted them — the split keys stay out then.
    pub forwarded_prompt_tokens: Option<u64>,
}

const NANOS_PER_MS: f64 = 1e6;
const NANOS_PER_SEC: f64 = 1e9;

impl Timings {
    /// The `timings` object of the OpenAI and Anthropic bodies.
    pub(crate) fn json(&self) -> Value {
        served_timings_json(self.load_ms, &self.run, self.device, self.queue_ms, self.forwarded_prompt_tokens)
    }

    /// Ollama's own duration fields, in nanoseconds: `load_duration`,
    /// `prompt_eval_duration` (to the first token), `eval_duration` (first token to the
    /// end), `total_duration` (load plus the whole generation).
    pub(super) fn ollama_into(&self, v: &mut Value) {
        let ns = |n: f64| n.max(0.0).round() as u64;
        v["load_duration"] = json!(ns(self.load_ms * NANOS_PER_MS));
        v["prompt_eval_duration"] = json!(ns(self.run.prefill_secs() * NANOS_PER_SEC));
        v["eval_duration"] = json!(ns(self.run.decode_secs * NANOS_PER_SEC));
        v["total_duration"] = json!(ns(self.load_ms * NANOS_PER_MS + self.run.total_secs * NANOS_PER_SEC));
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{frames, OLLAMA, WIRES};
    use super::super::{anthropic_envelope, completion_envelope, ollama_body, Usage, Wire};
    use super::*;

    /// A timed generation: 2.5 ms load after a 0.5 ms wait for the engine, first token at
    /// 40 ms, 3 tokens decoded over 0.1 s (all 3 forwards inside the window: 30 t/s, the
    /// rate Ollama's eval fields give too), 4 of 11 prompt tokens forwarded (7 cached).
    fn timed_usage() -> Usage {
        let run = GenerationTiming { prompt_tokens: 11, generated: 3, first_token_ms: Some(40.0), decode_secs: 0.1, total_secs: 0.14, cache_hit: true, unforwarded: 0 };
        Usage {
            timings: Some(Timings { load_ms: 2.5, run, device: RunDevice::default(), queue_ms: Some(0.5), forwarded_prompt_tokens: Some(4) }),
            ..Usage::counts(11, 3)
        }
    }

    fn assert_timings(v: &Value, at: &str) {
        assert_eq!(
            v["timings"],
            json!({
                "loadMs": 2.5, "firstTokenMs": 40.0, "decodeTokensPerSec": 30.0, "totalMs": 140.0,
                "queueMs": 0.5, "promptTokens": 11, "completionTokens": 3, "cacheHit": true,
                "forwardedPromptTokens": 4, "cachedPromptTokens": 7,
                "device": null, "gpuBusyMs": null, "gpuPeakBytes": null
            }),
            "{at}: {v}"
        );
    }

    fn assert_ollama_durations(v: &Value, at: &str) {
        assert_eq!(v["load_duration"], 2_500_000, "{at}: {v}");
        assert_eq!(v["prompt_eval_duration"], 40_000_000, "{at}: {v}");
        assert_eq!(v["eval_duration"], 100_000_000, "{at}: {v}");
        assert_eq!(v["total_duration"], 142_500_000, "{at}: {v}");
        assert_eq!((v["prompt_eval_count"].as_u64(), v["eval_count"].as_u64()), (Some(11), Some(3)), "{at}");
    }

    #[test]
    fn the_final_stream_frame_of_every_wire_carries_the_timings() {
        let usage = timed_usage();
        for wire in WIRES {
            let f = frames(wire, &wire.end("m", usage));
            match wire {
                Wire::OpenAiChat | Wire::OpenAiCompletion => {
                    let last = f.last().unwrap();
                    assert_eq!(last["choices"][0]["finish_reason"], "stop");
                    assert_timings(last, &format!("{wire:?}"));
                }
                Wire::Anthropic => {
                    let delta = f.iter().find(|x| x["type"] == "message_delta").unwrap();
                    assert_eq!(delta["usage"], json!({ "input_tokens": 11, "output_tokens": 3 }));
                    assert_timings(delta, "message_delta");
                }
                Wire::Ollama(_) => assert_ollama_durations(f.last().unwrap(), &format!("{wire:?}")),
            }
        }
    }

    #[test]
    fn whole_bodies_carry_the_timings_beside_usage() {
        let usage = timed_usage();
        let completion = completion_envelope("m", "hi", Some("stop"), Some(usage));
        assert_eq!(completion["usage"], usage.openai());
        assert_timings(&completion, "completion");
        assert_timings(&anthropic_envelope("m", json!([]), Some("end_turn"), usage), "message");
        for api in OLLAMA {
            assert_ollama_durations(&ollama_body(api, "m", "hi", Some(usage)), &format!("{api:?}"));
        }
    }

    #[test]
    fn regression_untimed_frames_carry_no_timings_and_message_start_never_does() {
        let untimed = Usage::counts(4, 2);
        for wire in WIRES {
            let body = wire.whole("m", "hi", untimed);
            assert!(!body.contains("timings") && !body.contains("load_duration"), "{wire:?}: {body}");
        }
        let start = frames(Wire::Anthropic, &Wire::Anthropic.start("m", 11)).remove(0);
        assert!(start["message"].get("timings").is_none(), "{start}");
        assert!(!Wire::OpenAiChat.text("m", "x").contains("timings"));
    }

    #[test]
    fn regression_unmeasured_waits_and_prompt_splits_are_left_out_total_ms_is_not() {
        let usage = Usage { timings: Some(Timings { queue_ms: None, forwarded_prompt_tokens: None, ..timed_usage().timings.unwrap() }), ..timed_usage() };
        let v = completion_envelope("m", "hi", Some("stop"), Some(usage));
        let t = &v["timings"];
        assert!(t.get("queueMs").is_none(), "no made-up wait: {t}");
        assert!(t.get("forwardedPromptTokens").is_none() && t.get("cachedPromptTokens").is_none(), "no made-up split: {t}");
        assert_eq!(t["totalMs"], 140.0, "the clock always measures the whole call: {t}");
        assert_eq!(t["promptTokens"].as_u64(), Some(11), "{t}");
    }

    #[test]
    fn regression_forwarded_and_cached_prompt_tokens_sum_to_the_prompt() {
        for forwarded in [0, 4, 11] {
            let usage = Usage { timings: Some(Timings { forwarded_prompt_tokens: Some(forwarded), ..timed_usage().timings.unwrap() }), ..timed_usage() };
            let t = completion_envelope("m", "hi", Some("stop"), Some(usage));
            let t = &t["timings"];
            assert_eq!(t["forwardedPromptTokens"].as_u64().unwrap() + t["cachedPromptTokens"].as_u64().unwrap(), 11, "{t}");
        }
    }
}
