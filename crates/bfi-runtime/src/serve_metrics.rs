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

mod device;

pub use device::{load_lines, RunDevice};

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

/// A [`GenerationTiming`], the text it timed and the device it ran on.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedGeneration {
    pub text: String,
    pub timing: GenerationTiming,
    pub device: RunDevice,
}

/// One generation on [`GenerationClock`], every token marked.
pub fn timed_generate(engine: &mut Engine, prompt: &str, params: SampleParams) -> Result<TimedGeneration> {
    timed_generate_marked(engine, prompt, params, || {})
}

/// [`timed_generate`], also calling `on_token` at every token: the first call and the last are at
/// the ends of the decode window.
pub fn timed_generate_marked(engine: &mut Engine, prompt: &str, params: SampleParams, mut on_token: impl FnMut()) -> Result<TimedGeneration> {
    let mut clock = GenerationClock::start(engine.forwarded_tokens());
    let text = engine.generate_stream(prompt, params, |_| {
        clock.mark_token();
        on_token();
        std::ops::ControlFlow::Continue(())
    })?;
    let timing = clock.stop(
        engine.last_prompt_tokens(),
        engine.last_generated_tokens(),
        engine.last_unforwarded_tokens(),
        engine.forwarded_tokens(),
    );
    let device = RunDevice::new(engine.device_report(), engine.last_device_usage());
    Ok(TimedGeneration { text, timing, device })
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
    pub device: RunDevice,
}

impl ServeMetrics {
    pub fn of(load_ms: f64, engine: &Engine, run: &TimedGeneration) -> Self {
        let resident_bytes = engine.weight_bytes() + engine.prefix_cache_bytes() as u64;
        Self::timed(load_ms, &run.timing, run.device, resident_bytes)
    }

    fn timed(load_ms: f64, run: &GenerationTiming, device: RunDevice, resident_bytes: u64) -> Self {
        Self {
            load_ms,
            first_token_ms: run.first_token_ms,
            decode_tokens_per_sec: run.decode_tokens_per_sec(),
            resident_bytes,
            cache_hit: run.cache_hit,
            prompt_tokens: run.prompt_tokens,
            completion_tokens: run.generated,
            device,
        }
    }

    /// One JSON object: the required keys, `promptTokens` / `completionTokens`, the device
    /// keys, then `extra` (e.g. `model`, bench rates). `firstTokenMs` is left out when nothing
    /// was generated, so a span sink lists it as missing rather than record a made-up time.
    pub fn to_json(&self, extra: &[(&str, Value)]) -> Value {
        let mut out = Map::new();
        out.insert("engine".into(), json!(SERVE_ENGINE));
        out.insert("host".into(), json!(SERVE_HOST));
        self.insert_timing(&mut out);
        out.insert("residentBytes".into(), json!(self.resident_bytes));
        for (key, value) in extra {
            out.insert((*key).to_string(), value.clone());
        }
        Value::Object(out)
    }

    /// The timing and device keys both the `own_model.serve` object and a served `timings`
    /// carry. `firstTokenMs` is left out when nothing was generated.
    fn insert_timing(&self, out: &mut Map<String, Value>) {
        out.insert("loadMs".into(), json!(round3(self.load_ms)));
        if let Some(t) = self.first_token_ms {
            out.insert("firstTokenMs".into(), json!(round3(t)));
        }
        out.insert("decodeTokensPerSec".into(), json!(round3(self.decode_tokens_per_sec)));
        out.insert("cacheHit".into(), json!(self.cache_hit));
        out.insert("promptTokens".into(), json!(self.prompt_tokens));
        out.insert("completionTokens".into(), json!(self.completion_tokens));
        self.device.insert_into(out);
    }
}

/// The `timings` object `bfi serve` puts on a response: `loadMs` (0 when the model was
/// already resident), `firstTokenMs`, `decodeTokensPerSec`, `promptTokens`,
/// `completionTokens`, `cacheHit`, `device`, `gpuBusyMs`, `gpuPeakBytes` — the same keys and
/// rounding as [`ServeMetrics::to_json`].
pub fn timings_json(load_ms: f64, run: &GenerationTiming, device: RunDevice) -> Value {
    let mut out = Map::new();
    ServeMetrics::timed(load_ms, run, device, 0).insert_timing(&mut out);
    Value::Object(out)
}

fn ms(secs: f64) -> f64 {
    secs * 1e3
}

fn round3(v: f64) -> f64 {
    (v * 1e3).round() / 1e3
}

#[cfg(test)]
mod tests;
