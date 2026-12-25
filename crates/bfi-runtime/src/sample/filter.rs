//! What [`super::target`] does to the `(id, weight)` candidates: the penalties, and the
//! top-k / top-p cuts, which order only as many candidates as they keep.

use std::cmp::Ordering;

use super::SampleParams;

/// Repeat penalty, then presence penalty, once per distinct id of `prev`. `vals[id]` is
/// `id`'s logit; an id past the end is ignored.
pub(super) fn penalise(vals: &mut [(u32, f32)], prev: &[u32], p: &SampleParams) {
    #[cfg(test)]
    crate::test_work::add(crate::test_work::Work::Penalised, prev.len());
    let repeats = (p.repeat_penalty - 1.0).abs() > f32::EPSILON;
    let mut seen = vec![false; vals.len()];
    for &id in prev {
        let id = id as usize;
        if id >= vals.len() || std::mem::replace(&mut seen[id], true) {
            continue;
        }
        let logit = &mut vals[id].1;
        if repeats {
            if *logit > 0.0 {
                *logit /= p.repeat_penalty;
            } else {
                *logit *= p.repeat_penalty;
            }
        }
        if p.presence_penalty != 0.0 {
            *logit -= p.presence_penalty;
        }
    }
}

/// Candidates top-p orders first, at least; each further chunk is at least [`CHUNK_GROWTH`]
/// times larger, so a nucleus of any size takes a few selections.
const FIRST_CHUNK: usize = 128;
const CHUNK_GROWTH: usize = 8;
/// A chunk larger than this fraction of what is left is not worth selecting: all of it is
/// ordered.
const SELECT_FRACTION: usize = 4;

/// Apply `p`'s top-k, then its top-p, to candidates in id order: what is kept is ordered
/// by weight, largest first, equal weights by id.
pub(super) fn top_k_top_p(vals: &mut Vec<(u32, f32)>, p: &SampleParams) {
    let k = (p.top_k > 0 && (p.top_k as usize) < vals.len()).then_some(p.top_k as usize);
    let nucleus = p.top_p < 1.0;
    if k.is_none() && !nucleus {
        return;
    }
    // NaN weights (infinite logits, or every token masked) have no order to select by. The
    // stable sort, where NaN ties with everything, decides what they give.
    let unordered = vals.iter().any(|v| v.1.is_nan());
    let mut sorted = 0;
    if let Some(k) = k {
        sorted = if unordered { sort_all(vals) } else { sort_next(vals, 0, k) };
        vals.truncate(k);
        sorted = sorted.min(k);
    }
    if nucleus {
        if unordered {
            sorted = sort_all(vals);
        }
        keep_nucleus(vals, p.top_p, sorted);
    }
}

/// Cut `vals` after the first candidate that brings the running weight to `top_p` (at
/// least one is kept). The first `sorted` are already in order.
fn keep_nucleus(vals: &mut Vec<(u32, f32)>, top_p: f32, mut sorted: usize) {
    let (mut cum, mut taken, mut chunk) = (0.0f32, 0, FIRST_CHUNK);
    // No candidate still to be ordered weighs more than this.
    let mut heaviest = if sorted == 0 { vals.iter().fold(0.0, |m: f32, v| m.max(v.1)) } else { 0.0 };
    while taken < vals.len() {
        if taken == sorted {
            let left = vals.len() - sorted;
            // The fewest candidates that can still reach `top_p`.
            let needed = ((top_p - cum) / heaviest) as usize;
            let n = needed.max(chunk);
            sorted = sort_next(vals, sorted, if n > left / SELECT_FRACTION { left } else { n });
            chunk *= CHUNK_GROWTH;
        }
        heaviest = vals[taken].1;
        cum += heaviest;
        taken += 1;
        if cum >= top_p {
            break;
        }
    }
    vals.truncate(taken);
}

/// Put the next `n` candidates in order after the `from` that already are; returns how
/// many are in order now.
fn sort_next(vals: &mut [(u32, f32)], from: usize, n: usize) -> usize {
    let rest = &mut vals[from..];
    let n = n.min(rest.len());
    if n < rest.len() {
        rest.select_nth_unstable_by(n, by_rank);
    }
    rest[..n].sort_unstable_by(by_rank);
    from + n
}

/// Largest weight first, equal weights by id: [`by_weight`] then id, as one integer
/// comparison. Softmax weights are never negative, so their bits order as they do.
fn by_rank(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    #[cfg(test)]
    crate::test_work::add(crate::test_work::Work::Compared, 1);
    let rank = |v: &(u32, f32)| (u64::from(!v.1.to_bits()) << 32) | u64::from(v.0);
    rank(a).cmp(&rank(b))
}

fn sort_all(vals: &mut [(u32, f32)]) -> usize {
    vals.sort_by(by_weight);
    vals.len()
}

fn by_weight(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    #[cfg(test)]
    crate::test_work::add(crate::test_work::Work::Compared, 1);
    b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
}
