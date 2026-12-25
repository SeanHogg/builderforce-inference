//! `target` as it was before [`super::super::filter`]: full sorts, a history set per
//! penalty and two copies of the logits. The differential tests hold the new one to it.

use std::collections::HashSet;

use super::super::constraint::parse_id_union;
use super::super::{argmax, SampleParams, Target};
use crate::test_work::{add, Work};

pub(super) fn target(logits: &[f32], prev: &[u32], p: &SampleParams) -> Target {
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
        for (i, l) in masked.iter_mut().enumerate() {
            if !allowed.contains(&(i as u32)) {
                *l = f32::NEG_INFINITY;
            }
        }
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
        add(Work::Penalised, prev.len() + vals.len());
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
        add(Work::Penalised, prev.len() + vals.len());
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
        vals.sort_by(|a, b| {
            add(Work::Compared, 1);
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        vals.truncate(p.top_k as usize);
    }

    if p.top_p < 1.0 {
        vals.sort_by(|a, b| {
            add(Work::Compared, 1);
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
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

    let sum = vals.iter().map(|(_, pr)| *pr).sum();
    Target::Weights(vals, sum)
}
