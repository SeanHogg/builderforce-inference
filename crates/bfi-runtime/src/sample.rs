//! Token sampler: greedy, temperature, top-k/p, min-p, repetition penalty,
//! and a small constrained-decode mask (GBNF subset / JSON object).

use std::collections::HashSet;

use crate::openai::DEFAULT_TEMPERATURE;
use crate::prompt_error::PromptError;
use crate::tools::ToolChoice;

mod constraint;
mod filter;
mod prefix;
mod seed;

pub use constraint::{apply_constraint, grammar_supported, token_pieces};
pub(crate) use constraint::{constrains, masked_next};
use constraint::parse_id_union;
#[cfg(test)]
use constraint::masked;
pub(crate) use prefix::ReplyPrefix;
pub(crate) use seed::Rng;
pub use seed::{add_entropy, fresh_seed, RequestSeed};

/// Sampling parameters for token generation.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleParams {
    /// Maximum tokens to generate. 0 = unlimited (bounded by the model's context).
    pub max_tokens: u32,
    /// `0` → greedy argmax.
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    /// Repetition penalty (applied before temperature). 1.0 = no penalty.
    pub repeat_penalty: f32,
    /// Presence penalty (applied after repeat penalty). 0 = no penalty.
    pub presence_penalty: f32,
    /// Where the request's one generator starts, any number as good as another: the same
    /// seed gives the same text. A request that gives none gets a [`fresh_seed`].
    pub seed: u64,
    /// GBNF grammar. Only a documented subset is enforced (see [`apply_constraint`]).
    pub grammar: Option<String>,
    /// OpenAI `response_format: json_object` — decoded text must stay a JSON-object prefix.
    pub json_object: bool,
    /// `required` / named `tool_choice` constrain decode to a JSON tool call.
    pub tool_choice: ToolChoice,
    /// Allowed function names from the request `tools` array.
    pub tool_names: Vec<String>,
}

impl SampleParams {
    /// The sampling of a chat that asks for none: what `bfi serve` fills a request's gaps
    /// with, and what `bfi run` chats with.
    pub fn unasked(seed: u64) -> Self {
        Self { temperature: DEFAULT_TEMPERATURE, seed, ..Self::default() }
    }

    /// How many tokens the answer to a prompt of `prompt_len` may have in a context of
    /// `n_ctx`: `max_tokens`, at most the room the prompt left. A prompt that leaves none
    /// is refused.
    pub(crate) fn token_budget(&self, prompt_len: usize, n_ctx: usize) -> Result<usize, PromptError> {
        if prompt_len >= n_ctx {
            return Err(PromptError::OverContext { tokens: prompt_len, n_ctx });
        }
        let room = n_ctx - prompt_len;
        Ok(match self.max_tokens as usize {
            0 => room,
            n => n.min(room),
        })
    }
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            seed: 0,
            grammar: None,
            json_object: false,
            tool_choice: ToolChoice::None,
            tool_names: Vec::new(),
        }
    }
}


/// What [`sample`] draws from after penalties, temperature and top-k/p/min-p: a forced
/// token (greedy, or a filter that left nothing) or `(id, weight)` pairs and the sum of
/// their weights, which need not be 1. Speculative verification judges a drafted token against exactly
/// this distribution, so the two can never disagree about what "the target" is.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Target {
    Token(u32),
    Weights(Vec<(u32, f32)>, f32),
}

impl Target {
    /// The next token: the forced one, or a draw from `rng`, which moves on.
    pub(crate) fn pick(self, rng: &mut Rng) -> u32 {
        match self {
            Target::Token(id) => id,
            // `target` always leaves a weight above 0, the largest logit's.
            Target::Weights(vals, sum) => draw(&vals, sum, rng.f32()).unwrap_or_else(|| argmax(vals.into_iter())),
        }
    }
}

/// One token id from `logits`, with a generator of its own from `p.seed`. Greedy when
/// `temperature == 0`. A decode loop keeps one generator for the whole request instead
/// ([`Target::pick`]), or every token would get the same draw.
pub fn sample(logits: &[f32], prev: &[u32], p: &SampleParams) -> u32 {
    target(logits, prev, p).pick(&mut Rng(p.seed))
}

/// Inverse-CDF pick at `u ∈ [0, 1)` from `(id, weight)` pairs whose weights add up to `sum`. Only an id whose weight is
/// above 0 is ever picked, whatever `u` is; `None` when there is none.
pub(crate) fn draw(vals: &[(u32, f32)], sum: f32, u: f32) -> Option<u32> {
    let r = u * sum;
    let mut cum = 0.0f32;
    for (id, prob) in vals {
        cum += *prob;
        // A weight of 0 leaves `cum` where it was, at or under `r`.
        if r < cum {
            return Some(*id);
        }
    }
    // Rounding left the whole sum under `r`.
    vals.iter().rev().find(|(_, pr)| *pr > 0.0).map(|(id, _)| *id)
}

/// The distribution [`sample`] draws from (see [`Target`]); one of its weights is above 0.
pub(crate) fn target(logits: &[f32], prev: &[u32], p: &SampleParams) -> Target {
    if logits.is_empty() {
        return Target::Token(0);
    }
    let penalised = ((p.repeat_penalty - 1.0).abs() > f32::EPSILON || p.presence_penalty != 0.0) && !prev.is_empty();
    let allowed = p.grammar.as_deref().and_then(parse_id_union);
    let best = || match &allowed {
        Some(ids) => best_allowed(constraint::allowed_logits(logits, ids)),
        None => argmax_of(logits),
    };
    if p.temperature <= 0.0 && !penalised {
        return Target::Token(best());
    }

    // Keep the vocabulary order for penalties, softmax and the sampling filters.
    let every = || logits.iter().enumerate().map(|(i, &v)| (i as u32, v));
    let within = |a: &HashSet<u32>| every().map(|(id, v)| (id, if a.contains(&id) { v } else { f32::NEG_INFINITY })).collect();
    let mut vals: Vec<(u32, f32)> = allowed.as_ref().map_or_else(|| every().collect(), within);
    if penalised {
        filter::penalise(&mut vals, prev, p);
    }

    let max = vals.iter().fold(f32::NEG_INFINITY, |m, (_, l)| m.max(*l)) / p.temperature;
    // Greedy; or no softmax exists: everything is masked, or the temperature is so small
    // that the largest logit overflows.
    if p.temperature <= 0.0 || !max.is_finite() {
        return Target::Token(argmax(vals.iter().copied()));
    }
    let mut total = softmax(&mut vals, p.temperature, max);
    filter::top_k_top_p(&mut vals, p);

    if p.min_p > 0.0 {
        let max_p = vals.iter().map(|(_, pr)| *pr).fold(0.0f32, f32::max);
        let thresh = p.min_p * max_p;
        vals.retain(|(_, pr)| *pr >= thresh);
        if vals.is_empty() {
            return Target::Token(best());
        }
    }

    // What a cut left, in the order it left it.
    if p.top_p < 1.0 || vals.len() < logits.len() {
        total = weight(&vals);
    }
    Target::Weights(vals, total)
}

/// Normalise in vocabulary order and return the sum of the rounded weights.
fn softmax(vals: &mut [(u32, f32)], temperature: f32, max: f32) -> f32 {
    let mut sum = 0.0f32;
    for (_, l) in vals.iter_mut() {
        *l = (*l / temperature - max).exp();
        sum += *l;
    }
    // Only a NaN logit makes the sum NaN. It weighs nothing, as one at -inf does.
    if sum.is_nan() {
        vals.iter_mut().filter(|(_, l)| l.is_nan()).for_each(|(_, l)| *l = 0.0);
        sum = vals.iter().map(|(_, l)| *l).sum();
    }
    // At least 1: the largest logit's own weight.
    let mut total = 0.0f32;
    for (_, l) in vals.iter_mut() {
        *l /= sum;
        total += *l;
    }
    total
}

/// Match the first maximum of a vocabulary scan in any traversal order.
/// Starting at id zero keeps the fallback when all values are NaN or -inf.
fn best_allowed(values: impl Iterator<Item = (u32, f32)>) -> u32 {
    let (mut best_id, mut best) = (0, f32::NEG_INFINITY);
    for (id, value) in values {
        if value > best || (value == best && id < best_id) {
            (best_id, best) = (id, value);
        }
    }
    best_id
}

pub(crate) fn weight(vals: &[(u32, f32)]) -> f32 {
    vals.iter().map(|(_, w)| *w).sum()
}

/// The first id with the largest value (0 when none beats -inf).
fn argmax(vals: impl Iterator<Item = (u32, f32)>) -> u32 {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, v) in vals {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// [`argmax`] of a whole vocabulary. Only the block with the first of the largest values is
/// looked through for its id; of the others, no more than the largest value is needed.
fn argmax_of(logits: &[f32]) -> u32 {
    const BLOCK: usize = 1024;
    let (mut from, mut best) = (0, f32::NEG_INFINITY);
    for (i, block) in logits.chunks(BLOCK).enumerate() {
        let most = largest(block);
        if most > best {
            (from, best) = (i * BLOCK, most);
        }
    }
    argmax((from as u32..).zip(logits[from..].iter().copied()).take(BLOCK))
}

/// The largest value, -inf when none beats that: a NaN never does. In lanes, which the
/// compiler makes one vector of.
fn largest(vals: &[f32]) -> f32 {
    let larger = |a: f32, b: f32| if b > a { b } else { a };
    let lanes = vals.chunks_exact(16);
    let rest = lanes.remainder().iter().copied().fold(f32::NEG_INFINITY, larger);
    let each = lanes.fold([f32::NEG_INFINITY; 16], |mut most, lane| {
        most.iter_mut().zip(lane).for_each(|(m, &v)| *m = larger(*m, v));
        most
    });
    each.into_iter().fold(rest, larger)
}

#[cfg(test)]
mod constraint_tests;
#[cfg(test)]
mod filter_tests;
#[cfg(test)]
mod nonfinite_tests;
#[cfg(test)]
mod seed_tests;
#[cfg(test)]
mod tests;
