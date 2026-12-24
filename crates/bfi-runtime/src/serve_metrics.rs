//! The `own_model.serve` metrics (own-model spec §4a): one timer path for a load and a
//! generation — [`GenerationClock`] and its ONE decode-rate definition
//! ([`GenerationTiming::decode_tokens_per_sec`]) — shared by `bfi run --metrics-json`,
//! `bfi serve` (every generating route), `bfi bench` (its pp / tg rows and speculative
//! comparisons) and `bfi bench --metrics-json`, so every number bfi reports comes from the
//! same clock and no two of them define tokens per second differently.
//!
//! The keys are the ones `@builderforce/model-artifact`'s `OWN_MODEL_STAGES` requires for
//! the `serve` stage; a host posts the object as the span's `attributes` unchanged.

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use serde_json::{json, Map, Value};

use crate::{Engine, EngineOptions, SampleParams};

/// The `serve` stage's required metric keys, in the contract's order.
pub const SERVE_METRIC_KEYS: &[&str] =
    &["engine", "host", "loadMs", "firstTokenMs", "decodeTokensPerSec", "residentBytes", "cacheHit"];

/// The `engine` and `host` values bfi reports (`EngineId` `bfi`; host `bfi` = the CLI).
pub const SERVE_ENGINE: &str = "bfi";
pub const SERVE_HOST: &str = "bfi";

/// [`Engine::load_with`], timed.
pub fn timed_load(path: &Path, options: EngineOptions) -> Result<(Engine, f64)> {
    let start = Instant::now();
    let engine = Engine::load_with(path, options)?;
    Ok((engine, ms(start.elapsed().as_secs_f64())))
}

/// The one clock of a generation: started at the call, marked at every token (or piece
/// of text) the engine reports, stopped at the end. `timed_generate` (the CLI, `bfi
/// bench`) and `bfi serve` (every generating route) all time with it.
///
/// The engine reports the first token as soon as it is chosen, before its forward, and
/// every later token after its forward (`Engine::generate_stream`): the decode window —
/// first mark to last mark — holds the forwards of all `generated` tokens and ends with
/// the last one; the prefix-cache insert and detokenize after the loop fall outside it.
#[derive(Debug, Clone, Copy)]
pub struct GenerationClock {
    start: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    /// [`Engine::forwarded_tokens`] at the start: a prefix-cache hit forwards fewer.
    forwarded_before: u64,
}

impl GenerationClock {
    /// Start timing; `forwarded_before` is the engine's [`Engine::forwarded_tokens`] now.
    pub fn start(forwarded_before: u64) -> Self {
        Self { start: Instant::now(), first: None, last: None, forwarded_before }
    }

    /// A token (or piece of text) came out: the first mark opens the decode window, the
    /// latest closes it.
    pub fn mark_token(&mut self) {
        let now = Instant::now();
        self.first.get_or_insert(now);
        self.last = Some(now);
    }

    /// Stop: the generation read `prompt_tokens`, made `generated` (of which `unforwarded`
    /// were never forwarded: [`Engine::last_unforwarded_tokens`]), and the engine has
    /// forwarded `forwarded_after` prompt tokens in all.
    pub fn stop(&self, prompt_tokens: usize, generated: usize, unforwarded: usize, forwarded_after: u64) -> GenerationTiming {
        let marks = Marks { start: self.start, first: self.first, last: self.last, end: Instant::now() };
        let mut timing = GenerationTiming::of(marks, prompt_tokens, generated, forwarded_after.saturating_sub(self.forwarded_before));
        timing.unforwarded = unforwarded;
        timing
    }
}

/// The instants a [`GenerationClock`] recorded.
#[derive(Debug, Clone, Copy)]
struct Marks {
    start: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    end: Instant,
}

/// One generation, timed from the call: time to the first token, then the decode window
/// from the first token chosen to the last token's forward (the prefill excluded, as
/// llama-bench's `tg` excludes it).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GenerationTiming {
    pub prompt_tokens: usize,
    pub generated: usize,
    /// `None` when nothing was generated (the first token was EOS, or the prompt filled
    /// the context).
    pub first_token_ms: Option<f64>,
    /// Seconds from the first token chosen to the last token reported (after its forward).
    pub decode_secs: f64,
    /// Seconds from the call to the end (prefill + decode + the work after the loop).
    pub total_secs: f64,
    /// Part of the prompt came from the prefix cache (fewer prompt tokens were forwarded
    /// than the prompt has).
    pub cache_hit: bool,
    /// Generated tokens never forwarded (a completed tool call's last token): the window
    /// holds that many fewer forwards ([`GenerationTiming::window_forwards`]).
    pub unforwarded: usize,
}

impl GenerationTiming {
    fn of(m: Marks, prompt_tokens: usize, generated: usize, forwarded: u64) -> Self {
        Self {
            prompt_tokens,
            generated,
            first_token_ms: m.first.map(|t| ms(t.duration_since(m.start).as_secs_f64())),
            decode_secs: match (m.first, m.last) {
                (Some(a), Some(b)) => b.duration_since(a).as_secs_f64(),
                _ => 0.0,
            },
            total_secs: m.end.duration_since(m.start).as_secs_f64(),
            cache_hit: cache_hit(prompt_tokens, forwarded),
            unforwarded: 0,
        }
    }

    /// The forwards actually run inside the decode window: [`decode_forwards`] of the
    /// generated tokens, less the ones never forwarded.
    pub fn window_forwards(&self) -> usize {
        decode_forwards(self.generated).saturating_sub(self.unforwarded)
    }

    /// THE decode rate: the forwards inside the decode window ([`Self::window_forwards`])
    /// per second of it — never the count asked for, and 0 for an empty window.
    pub fn decode_tokens_per_sec(&self) -> f64 {
        tokens_per_sec(self.window_forwards(), self.decode_secs)
    }

    /// The prefill rate: prompt tokens read per second to the first token.
    pub fn prefill_tokens_per_sec(&self) -> f64 {
        tokens_per_sec(self.prompt_tokens, self.prefill_secs())
    }

    /// Seconds from the call to the first token (the prefill); the whole call when
    /// nothing was generated.
    pub fn prefill_secs(&self) -> f64 {
        self.first_token_ms.map_or(self.total_secs, |t| t / 1e3)
    }
}

/// Forwards inside the decode window of a `generated`-token run: all of them once a second
/// token closes the window, none when one token (or none) came out and the window is empty.
pub fn decode_forwards(generated: usize) -> usize {
    if generated >= 2 { generated } else { 0 }
}

/// `tokens` per second over `secs`: 0 for no tokens or an empty (or negative) window,
/// never `n / 1e-9` (a window closed by a single mark would read as ~n × 10⁹ tok/s).
pub fn tokens_per_sec(tokens: usize, secs: f64) -> f64 {
    if tokens == 0 || secs.is_nan() || secs <= 0.0 {
        return 0.0;
    }
    tokens as f64 / secs
}

/// Part of a `prompt_tokens` prompt came from the prefix cache: only `forwarded` were run.
fn cache_hit(prompt_tokens: usize, forwarded: u64) -> bool {
    prompt_tokens > 0 && (forwarded as usize) < prompt_tokens
}

/// A [`GenerationTiming`] and the text it timed.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedGeneration {
    pub text: String,
    pub timing: GenerationTiming,
}

/// One generation on [`GenerationClock`], every token marked.
pub fn timed_generate(engine: &mut Engine, prompt: &str, params: SampleParams) -> Result<TimedGeneration> {
    let mut clock = GenerationClock::start(engine.forwarded_tokens());
    let text = engine.generate_stream(prompt, params, |_| {
        clock.mark_token();
        std::ops::ControlFlow::Continue(())
    })?;
    let timing = clock.stop(
        engine.last_prompt_tokens(),
        engine.last_generated_tokens(),
        engine.last_unforwarded_tokens(),
        engine.forwarded_tokens(),
    );
    Ok(TimedGeneration { text, timing })
}

/// The `own_model.serve` attributes of one load + generation.
#[derive(Debug, Clone, PartialEq)]
pub struct ServeMetrics {
    pub load_ms: f64,
    pub first_token_ms: Option<f64>,
    pub decode_tokens_per_sec: f64,
    /// Weights as held (merged adapter targets at f32) plus the prefix cache.
    pub resident_bytes: u64,
    pub cache_hit: bool,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

impl ServeMetrics {
    pub fn of(load_ms: f64, engine: &Engine, run: &TimedGeneration) -> Self {
        let run = &run.timing;
        Self {
            load_ms,
            first_token_ms: run.first_token_ms,
            decode_tokens_per_sec: run.decode_tokens_per_sec(),
            resident_bytes: engine.weight_bytes() + engine.prefix_cache_bytes() as u64,
            cache_hit: run.cache_hit,
            prompt_tokens: run.prompt_tokens,
            completion_tokens: run.generated,
        }
    }

    /// One JSON object: the required keys, then `promptTokens` / `completionTokens`, then
    /// `extra` (e.g. `model`, bench rates). `firstTokenMs` is left out when nothing was
    /// generated, so a span sink lists it as missing rather than record a made-up time.
    pub fn to_json(&self, extra: &[(&str, Value)]) -> Value {
        let mut out = Map::new();
        out.insert("engine".into(), json!(SERVE_ENGINE));
        out.insert("host".into(), json!(SERVE_HOST));
        insert_timing(&mut out, self.load_ms, self.first_token_ms, self.decode_tokens_per_sec, self.cache_hit, self.prompt_tokens, self.completion_tokens);
        out.insert("residentBytes".into(), json!(self.resident_bytes));
        for (key, value) in extra {
            out.insert((*key).to_string(), value.clone());
        }
        Value::Object(out)
    }
}

/// The `timings` object `bfi serve` puts on a response: `loadMs` (0 when the model was
/// already resident), `firstTokenMs`, `decodeTokensPerSec`, `promptTokens`,
/// `completionTokens`, `cacheHit` — the same keys and rounding as [`ServeMetrics::to_json`].
pub fn timings_json(load_ms: f64, run: &GenerationTiming) -> Value {
    let mut out = Map::new();
    insert_timing(&mut out, load_ms, run.first_token_ms, run.decode_tokens_per_sec(), run.cache_hit, run.prompt_tokens, run.generated);
    Value::Object(out)
}

/// The timing keys both the `own_model.serve` object and a served `timings` carry.
/// `firstTokenMs` is left out when nothing was generated.
fn insert_timing(
    out: &mut Map<String, Value>,
    load_ms: f64,
    first_token_ms: Option<f64>,
    decode_tokens_per_sec: f64,
    cache_hit: bool,
    prompt_tokens: usize,
    completion_tokens: usize,
) {
    out.insert("loadMs".into(), json!(round3(load_ms)));
    if let Some(t) = first_token_ms {
        out.insert("firstTokenMs".into(), json!(round3(t)));
    }
    out.insert("decodeTokensPerSec".into(), json!(round3(decode_tokens_per_sec)));
    out.insert("cacheHit".into(), json!(cache_hit));
    out.insert("promptTokens".into(), json!(prompt_tokens));
    out.insert("completionTokens".into(), json!(completion_tokens));
}

fn ms(secs: f64) -> f64 {
    secs * 1e3
}

fn round3(v: f64) -> f64 {
    (v * 1e3).round() / 1e3
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metrics(first: Option<f64>) -> ServeMetrics {
        ServeMetrics {
            load_ms: 12.34567,
            first_token_ms: first,
            decode_tokens_per_sec: 41.5,
            resident_bytes: 4096,
            cache_hit: true,
            prompt_tokens: 7,
            completion_tokens: 3,
        }
    }

    #[test]
    fn the_json_carries_every_required_serve_key() {
        let v = metrics(Some(80.0)).to_json(&[("model", json!("m"))]);
        for key in SERVE_METRIC_KEYS {
            assert!(v.get(*key).is_some(), "missing {key}: {v}");
        }
        assert_eq!(
            v,
            json!({
                "engine": "bfi", "host": "bfi", "loadMs": 12.346, "firstTokenMs": 80.0,
                "decodeTokensPerSec": 41.5, "residentBytes": 4096, "cacheHit": true,
                "promptTokens": 7, "completionTokens": 3, "model": "m"
            })
        );
    }

    #[test]
    fn regression_first_token_ms_is_left_out_when_nothing_was_generated() {
        let v = metrics(None).to_json(&[]);
        assert!(v.get("firstTokenMs").is_none(), "{v}");
        assert_eq!(v["engine"], "bfi");
    }

    #[test]
    fn regression_the_decode_rate_counts_every_forward_in_the_window() {
        let run = GenerationTiming {
            prompt_tokens: 4,
            generated: 11,
            first_token_ms: Some(5.0),
            decode_secs: 0.5,
            total_secs: 0.505,
            cache_hit: false,
            unforwarded: 0,
        };
        // All 11 forwards sit between the first token chosen and the last one's forward.
        assert_eq!(run.decode_tokens_per_sec(), 22.0);
        assert_eq!(GenerationTiming { generated: 0, decode_secs: 0.0, ..run }.decode_tokens_per_sec(), 0.0);
        assert_eq!(GenerationTiming { generated: 1, decode_secs: 0.0, ..run }.decode_tokens_per_sec(), 0.0, "an empty window");
        assert_eq!(run.prefill_secs(), 0.005);
        assert_eq!(run.prefill_tokens_per_sec(), 4.0 / 0.005);
        assert_eq!(GenerationTiming { first_token_ms: None, ..run }.prefill_secs(), 0.505);
    }

    #[test]
    fn decode_forwards_and_tokens_per_sec_are_the_one_rate_definition() {
        assert_eq!(decode_forwards(128), 128);
        assert_eq!(decode_forwards(2), 2);
        assert_eq!(decode_forwards(1), 0, "reported before its forward: an empty window");
        assert_eq!(decode_forwards(0), 0);
        assert_eq!(tokens_per_sec(32, 0.5), 64.0);
        assert_eq!(tokens_per_sec(0, 0.0), 0.0);
    }

    #[test]
    fn regression_one_mark_with_three_generated_is_zero_not_a_billion_tokens_per_sec() {
        // The streamed route once marked on text: a held-back UTF-8 tail left one mark, so
        // the window was 0 s while 3 tokens were generated.
        let mut clock = GenerationClock::start(0);
        clock.mark_token();
        let t = clock.stop(4, 3, 0, 4);
        assert_eq!(t.decode_secs, 0.0);
        assert_eq!(t.decode_tokens_per_sec(), 0.0);
        assert_eq!(tokens_per_sec(3, 0.0), 0.0);
        assert_eq!(tokens_per_sec(3, -1.0), 0.0);
        assert_eq!(tokens_per_sec(3, f64::NAN), 0.0);
        assert_eq!(GenerationTiming { prompt_tokens: 0, first_token_ms: Some(0.0), ..t }.prefill_tokens_per_sec(), 0.0);
    }

    #[test]
    fn served_timings_carry_the_serve_timing_keys() {
        let run = GenerationTiming { prompt_tokens: 7, generated: 3, first_token_ms: Some(80.0), decode_secs: 0.05, total_secs: 0.13, cache_hit: true, unforwarded: 0 };
        assert_eq!(
            timings_json(0.0, &run),
            json!({
                "loadMs": 0.0, "firstTokenMs": 80.0, "decodeTokensPerSec": 60.0,
                "cacheHit": true, "promptTokens": 7, "completionTokens": 3
            })
        );
        let none = timings_json(12.0, &GenerationTiming { first_token_ms: None, ..run });
        assert!(none.get("firstTokenMs").is_none(), "{none}");
    }

    #[test]
    fn the_clock_measures_first_token_and_decode_from_its_marks() {
        let t0 = Instant::now();
        let at = |ms: u64| t0 + std::time::Duration::from_millis(ms);
        let marks = Marks { start: t0, first: Some(at(20)), last: Some(at(100)), end: at(120) };
        let t = GenerationTiming::of(marks, 8, 3, 8);
        assert!((t.first_token_ms.unwrap() - 20.0).abs() < 1e-6, "{t:?}");
        // The window closes at the last token, not at the end of the call.
        assert!((t.decode_secs - 0.08).abs() < 1e-9 && (t.total_secs - 0.12).abs() < 1e-9, "{t:?}");
        assert!(!t.cache_hit, "every prompt token was forwarded");
        let none = GenerationTiming::of(Marks { first: None, last: None, ..marks }, 8, 0, 8);
        assert_eq!((none.first_token_ms, none.decode_secs), (None, 0.0));
    }

    #[test]
    fn regression_a_cache_hit_is_fewer_tokens_forwarded_than_the_prompt_has() {
        assert!(cache_hit(10, 2));
        assert!(!cache_hit(10, 10));
        assert!(!cache_hit(0, 0), "an empty prompt is not a hit");
        let mut clock = GenerationClock::start(100);
        clock.mark_token();
        let first = clock.first;
        assert_eq!(clock.last, first, "one mark opens and closes the window");
        clock.mark_token();
        assert_eq!(clock.first, first, "only the first mark opens the window");
        assert!(clock.last >= first, "the latest mark closes it");
        assert!(clock.stop(10, 1, 0, 103).cache_hit, "3 of 10 forwarded");
    }

    #[test]
    fn regression_a_tool_stop_run_counts_the_forwards_it_ran_not_the_tokens_it_made() {
        // 4 tokens, the last a completed tool call appended without a forward: 3 forwards
        // sit in the window, so 3 / 0.5 s, not 4 / 0.5 s.
        let run = GenerationTiming {
            prompt_tokens: 4,
            generated: 4,
            first_token_ms: Some(5.0),
            decode_secs: 0.5,
            total_secs: 0.505,
            cache_hit: false,
            unforwarded: 1,
        };
        assert_eq!(run.window_forwards(), 3);
        assert_eq!(run.decode_tokens_per_sec(), 6.0);
        assert_eq!(GenerationTiming { unforwarded: 0, ..run }.decode_tokens_per_sec(), 8.0);
        let mut clock = GenerationClock::start(0);
        clock.mark_token();
        assert_eq!(clock.stop(4, 4, 1, 4).unforwarded, 1, "the clock carries what the engine reports");
    }
}
