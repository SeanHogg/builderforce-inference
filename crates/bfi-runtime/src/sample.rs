//! Token sampler: greedy, temperature, top-k/p, min-p, repetition penalty,
//! and a small constrained-decode mask (GBNF subset / JSON object).

use std::collections::HashSet;

use crate::tools::ToolChoice;

mod constraint;

pub use constraint::apply_constraint;
pub(crate) use constraint::constrains;
use constraint::{mask_ids, parse_id_union};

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
    if p.temperature <= 0.0 && !penalised && allowed.is_none() {
        return Target::Token(argmax(logits.iter().enumerate().map(|(i, &v)| (i as u32, v))));
    }

    let mut masked: Vec<f32> = logits.to_vec();
    if let Some(allowed) = &allowed {
        mask_ids(&mut masked, allowed);
    }
    let logits = masked.as_slice();

    let mut vals: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();

    // Apply repeat penalty first.
    if (p.repeat_penalty - 1.0).abs() > f32::EPSILON && !prev.is_empty() {
        let seen: HashSet<u32> = prev.iter().copied().collect();
        for (id, logit) in vals.iter_mut() {
            if seen.contains(id) {
                if *logit > 0.0 {
                    *logit /= p.repeat_penalty;
                } else {
                    *logit *= p.repeat_penalty;
                }
            }
        }
    }

    // Apply presence penalty after repeat penalty.
    if p.presence_penalty != 0.0 && !prev.is_empty() {
        let seen: HashSet<u32> = prev.iter().copied().collect();
        for (id, logit) in vals.iter_mut() {
            if seen.contains(id) {
                *logit -= p.presence_penalty;
            }
        }
    }

    if p.temperature <= 0.0 {
        return Target::Token(argmax(vals.iter().copied()));
    }

    for (_, logit) in vals.iter_mut() {
        *logit /= p.temperature;
    }

    let max = vals
        .iter()
        .map(|(_, l)| *l)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (_, l) in vals.iter_mut() {
        *l = (*l - max).exp();
        sum += *l;
    }
    if sum > 0.0 {
        for (_, l) in vals.iter_mut() {
            *l /= sum;
        }
    }

    if p.top_k > 0 && (p.top_k as usize) < vals.len() {
        vals.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        vals.truncate(p.top_k as usize);
    }

    if p.top_p < 1.0 {
        vals.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0.0f32;
        let mut cut = vals.len();
        for (i, (_, prob)) in vals.iter().enumerate() {
            cum += *prob;
            if cum >= p.top_p {
                cut = i + 1;
                break;
            }
        }
        vals.truncate(cut.max(1));
    }

    if p.min_p > 0.0 {
        let max_p = vals.iter().map(|(_, pr)| *pr).fold(0.0f32, f32::max);
        let thresh = p.min_p * max_p;
        vals.retain(|(_, pr)| *pr >= thresh);
        if vals.is_empty() {
            return Target::Token(argmax(logits.iter().enumerate().map(|(i, &v)| (i as u32, v))));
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
mod tests;
