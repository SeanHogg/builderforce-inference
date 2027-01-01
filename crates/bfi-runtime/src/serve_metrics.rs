//! The `own_model.serve` metrics (own-model spec §4a): one timer path for a load and a
//! generation — [`GenerationClock`] and its ONE decode-rate definition
//! ([`GenerationTiming::decode_tokens_per_sec`]) — shared by `bfi run --metrics-json`,
//! `bfi serve` (every generating route), `bfi bench` (its pp / tg rows and speculative
//! comparisons) and `bfi bench --metrics-json`, so every number bfi reports comes from the
//! same clock and no two of them define tokens per second differently.
//!
//! The keys are the ones `@builderforce/model-artifact`'s `OWN_MODEL_STAGES` requires for
//! the `serve` stage; a host posts the object as the span's `attributes` unchanged.
//!
//! Beyond the required keys, and only where they are measured, the object carries:
//! `totalMs` (the whole generation call, start to end), `queueMs` (the wait for the
//! engine before work started — left out when nothing measured it, as `firstTokenMs` is
//! when nothing was generated), `forwardedPromptTokens` / `cachedPromptTokens` (the
//! prompt's split; they sum to `promptTokens`), and the held-memory keys: `heldBytes`,
//! the engine's full held memory ([`Engine::held_bytes`]: weights + prefix cache + draft),
//! and `draftBytes`, the draft's share of it. `residentBytes` keeps its meaning: weights
//! + prefix cache.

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

    /// Prompt tokens forwarded between the clock's start and `forwarded_after` (the rest
    /// of the prompt came from the prefix cache: [`Engine::forwarded_tokens`] counts
    /// prefill forwards, not decode steps).
    pub fn forwarded(&self, forwarded_after: u64) -> u64 {
        forwarded_after.saturating_sub(self.forwarded_before)
    }

    /// Stop: the generation read `prompt_tokens`, made `generated` (of which `unforwarded`
    /// were never forwarded: [`Engine::last_unforwarded_tokens`]), and the engine has
    /// forwarded `forwarded_after` prompt tokens in all.
    pub fn stop(&self, prompt_tokens: usize, generated: usize, unforwarded: usize, forwarded_after: u64) -> GenerationTiming {
        let marks = Marks { start: self.start, first: self.first, last: self.last, end: Instant::now() };
        let mut timing = GenerationTiming::of(marks, prompt_tokens, generated, self.forwarded(forwarded_after));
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
    /// Prompt tokens the engine forwarded (prefix-cache misses): the rest of
    /// `timing.prompt_tokens` came from the prefix cache.
    pub forwarded_prompt_tokens: u64,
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
    let forwarded_after = engine.forwarded_tokens();
    let timing = clock.stop(
        engine.last_prompt_tokens(),
        engine.last_generated_tokens(),
        engine.last_unforwarded_tokens(),
        forwarded_after,
    );
    let device = RunDevice::new(engine.device_report(), engine.last_device_usage());
    Ok(TimedGeneration { text, timing, device, forwarded_prompt_tokens: clock.forwarded(forwarded_after) })
}

/// The `own_model.serve` attributes of one load + generation.
#[derive(Debug, Clone, PartialEq)]
pub struct ServeMetrics {
    pub load_ms: f64,
    pub first_token_ms: Option<f64>,
    pub decode_tokens_per_sec: f64,
    /// The whole generation call, start to end.
    pub total_ms: f64,
    /// Weights as held (merged adapter targets at f32) plus the prefix cache.
    pub resident_bytes: u64,
    /// The engine's full held memory ([`Engine::held_bytes`]): weights + prefix cache + draft.
    pub held_bytes: u64,
    /// The draft model's held memory: `held_bytes` beyond `resident_bytes`.
    pub draft_bytes: u64,
    pub cache_hit: bool,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Prompt tokens the engine forwarded; the rest came from the prefix cache
    /// ([`Self::cached_prompt_tokens`]). `None` when nothing counted them: the split keys
    /// are left out of the JSON then, never guessed.
    pub forwarded_prompt_tokens: Option<u64>,
    /// The wait for the engine before work started (never the load or the decode);
    /// `None` when nothing measured it — left out of the JSON then, like `firstTokenMs`.
    pub queue_ms: Option<f64>,
    pub device: RunDevice,
}

impl ServeMetrics {
    pub fn of(load_ms: f64, engine: &Engine, run: &TimedGeneration) -> Self {
        let resident_bytes = engine.weight_bytes() + engine.prefix_cache_bytes() as u64;
        let held_bytes = engine.held_bytes();
        let mut metrics = Self::timed(load_ms, &run.timing, run.device, resident_bytes, Some(run.forwarded_prompt_tokens), None);
        // Engine::held_bytes is weights + prefix cache + draft: what is held beyond the
        // resident bytes is the draft's.
        metrics.held_bytes = held_bytes;
        metrics.draft_bytes = held_bytes.saturating_sub(resident_bytes);
        metrics
    }

    fn timed(
        load_ms: f64,
        run: &GenerationTiming,
        device: RunDevice,
        resident_bytes: u64,
        forwarded_prompt_tokens: Option<u64>,
        queue_ms: Option<f64>,
    ) -> Self {
        Self {
            load_ms,
            first_token_ms: run.first_token_ms,
            decode_tokens_per_sec: run.decode_tokens_per_sec(),
            total_ms: ms(run.total_secs),
            resident_bytes,
            held_bytes: resident_bytes,
            draft_bytes: 0,
            cache_hit: run.cache_hit,
            prompt_tokens: run.prompt_tokens,
            completion_tokens: run.generated,
            forwarded_prompt_tokens,
            queue_ms,
            device,
        }
    }

    /// Prompt tokens served from the prefix cache: the prompt less what was forwarded.
    /// `forwardedPromptTokens` + `cachedPromptTokens` is `prompt_tokens`; `None` when the
    /// forwarded count was not measured.
    pub fn cached_prompt_tokens(&self) -> Option<usize> {
        self.forwarded_prompt_tokens.map(|forwarded| self.prompt_tokens.saturating_sub(forwarded as usize))
    }

    /// One JSON object: the required keys, `totalMs`, `promptTokens` / `completionTokens`
    /// with the forwarded/cached split, the held-memory keys, the device keys, then
    /// `extra` (e.g. `model`, bench rates). `firstTokenMs` is left out when nothing was
    /// generated, `queueMs` when no wait was measured, so a span sink lists them as
    /// missing rather than record a made-up time.
    pub fn to_json(&self, extra: &[(&str, Value)]) -> Value {
        let mut out = Map::new();
        out.insert("engine".into(), json!(SERVE_ENGINE));
        out.insert("host".into(), json!(SERVE_HOST));
        self.insert_timing(&mut out);
        out.insert("residentBytes".into(), json!(self.resident_bytes));
        out.insert("heldBytes".into(), json!(self.held_bytes));
        out.insert("draftBytes".into(), json!(self.draft_bytes));
        for (key, value) in extra {
            out.insert((*key).to_string(), value.clone());
        }
        Value::Object(out)
    }

    /// The timing and device keys both the `own_model.serve` object and a served `timings`
    /// carry. `firstTokenMs` is left out when nothing was generated, `queueMs` when no
    /// wait was measured, and the forwarded/cached split when it was not counted.
    fn insert_timing(&self, out: &mut Map<String, Value>) {
        out.insert("loadMs".into(), json!(round3(self.load_ms)));
        if let Some(t) = self.first_token_ms {
            out.insert("firstTokenMs".into(), json!(round3(t)));
        }
        out.insert("decodeTokensPerSec".into(), json!(round3(self.decode_tokens_per_sec)));
        out.insert("totalMs".into(), json!(round3(self.total_ms)));
        if let Some(q) = self.queue_ms {
            out.insert("queueMs".into(), json!(round3(q)));
        }
        out.insert("cacheHit".into(), json!(self.cache_hit));
        out.insert("promptTokens".into(), json!(self.prompt_tokens));
        out.insert("completionTokens".into(), json!(self.completion_tokens));
        if let (Some(forwarded), Some(cached)) = (self.forwarded_prompt_tokens, self.cached_prompt_tokens()) {
            out.insert("forwardedPromptTokens".into(), json!(forwarded));
            out.insert("cachedPromptTokens".into(), json!(cached));
        }
        self.device.insert_into(out);
    }
}

/// The `timings` object `bfi serve` puts on a response: `loadMs` (0 when the model was
/// already resident), `firstTokenMs`, `decodeTokensPerSec`, `totalMs`, `promptTokens`,
/// `completionTokens`, `cacheHit`, `device`, `gpuBusyMs`, `gpuPeakBytes` — the same keys and
/// rounding as [`ServeMetrics::to_json`]. The server adds `queueMs` and the
/// forwarded/cached prompt split through [`served_timings_json`].
pub fn timings_json(load_ms: f64, run: &GenerationTiming, device: RunDevice) -> Value {
    served_timings_json(load_ms, run, device, None, None)
}

/// [`timings_json`], with the measures only the server has: `queue_ms`, the wait for the
/// engine before work started (`None` leaves `queueMs` out), and
/// `forwarded_prompt_tokens` (`Some` gives `forwardedPromptTokens` / `cachedPromptTokens`,
/// which sum to `promptTokens`).
pub fn served_timings_json(
    load_ms: f64,
    run: &GenerationTiming,
    device: RunDevice,
    queue_ms: Option<f64>,
    forwarded_prompt_tokens: Option<u64>,
) -> Value {
    let mut out = Map::new();
    ServeMetrics::timed(load_ms, run, device, 0, forwarded_prompt_tokens, queue_ms).insert_timing(&mut out);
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
