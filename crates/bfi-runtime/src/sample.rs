//! Token sampler: greedy, temperature, top-k/p, min-p, repetition penalty,
//! and a small constrained-decode mask (GBNF subset / JSON object).

use std::collections::HashSet;

use crate::prompt_error::PromptError;
use crate::tools::ToolChoice;

mod constraint;
mod filter;
mod prefix;

pub use constraint::{apply_constraint, token_pieces};
pub(crate) use constraint::{constrains, masked_next};
use constraint::parse_id_union;
#[cfg(test)]
use constraint::masked;
pub(crate) use prefix::ReplyPrefix;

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
/// token (greedy, or a filter that left nothing) or `(id, weight)` pairs whose weights
/// need not sum to 1. Speculative verification judges a drafted token against exactly
/// this distribution, so the two can never disagree about what "the target" is.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Target {
    Token(u32),
    Weights(Vec<(u32, f32)>),
}

/// Sample a token id from `logits`. Greedy when `temperature == 0`.
pub fn sample(logits: &[f32], prev: &[u32], p: &SampleParams) -> u32 {
    match target(logits, prev, p) {
        Target::Token(id) => id,
        Target::Weights(vals) => draw(&vals, Rng(p.seed).f32()),
    }
}

/// Inverse-CDF pick from `(id, weight)` pairs at `u ∈ [0, 1)`.
pub(crate) fn draw(vals: &[(u32, f32)], u: f32) -> u32 {
    let sum: f32 = vals.iter().map(|(_, pr)| *pr).sum();
    let r = u * sum.max(0.0);
    let mut cum = 0.0f32;
    for (id, prob) in vals {
        cum += *prob;
        if r <= cum {
            return *id;
        }
    }
    vals.last().map(|(id, _)| *id).unwrap_or(0)
}

/// The distribution [`sample`] draws from (see [`Target`]).
pub(crate) fn target(logits: &[f32], prev: &[u32], p: &SampleParams) -> Target {
    if logits.is_empty() {
        return Target::Token(0);
    }
    // Plain greedy (no penalty, no id mask): the argmax of the logits as they are, with
    // no full-vocabulary copies (a decode step's sampling cost).
    let penalised = ((p.repeat_penalty - 1.0).abs() > f32::EPSILON || p.presence_penalty != 0.0) && !prev.is_empty();
    // The id-union grammar, parsed once per token.
    let allowed = p.grammar.as_deref().and_then(parse_id_union);
    // Without a grammar the ids are never tested, which would cost every token of a plain
    // request a check per vocabulary entry.
    let every = || logits.iter().enumerate().map(|(i, &v)| (i as u32, v));
    // The logits, -inf for every id outside the grammar.
    let within = |a: &HashSet<u32>| every().map(|(id, v)| (id, if a.contains(&id) { v } else { f32::NEG_INFINITY })).collect();
    let best = || match &allowed {
        Some(a) => argmax(every().filter(|(id, _)| a.contains(id))),
        None => argmax(every()),
    };
    if p.temperature <= 0.0 && !penalised {
        return Target::Token(best());
    }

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
    let mut sum = 0.0f32;
    for (_, l) in vals.iter_mut() {
        *l = (*l / p.temperature - max).exp();
        sum += *l;
    }
    // Only a NaN logit makes the sum NaN. It weighs nothing, as one at -inf does.
    if sum.is_nan() {
        vals.iter_mut().filter(|(_, l)| l.is_nan()).for_each(|(_, l)| *l = 0.0);
        sum = vals.iter().map(|(_, l)| *l).sum();
    }
    // At least 1: the largest logit's own weight.
    for (_, l) in vals.iter_mut() {
        *l /= sum;
    }

    filter::top_k_top_p(&mut vals, p);

    if p.min_p > 0.0 {
        let max_p = vals.iter().map(|(_, pr)| *pr).fold(0.0f32, f32::max);
        let thresh = p.min_p * max_p;
        vals.retain(|(_, pr)| *pr >= thresh);
        if vals.is_empty() {
            return Target::Token(best());
        }
    }

    Target::Weights(vals)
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

/// xorshift64* — no extra rand crate.
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub(crate) fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)
    }
}

#[cfg(test)]
mod constraint_tests;
#[cfg(test)]
mod filter_tests;
#[cfg(test)]
mod nonfinite_tests;
#[cfg(test)]
mod tests;
