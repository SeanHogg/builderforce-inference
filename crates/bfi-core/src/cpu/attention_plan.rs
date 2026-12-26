//! How [`super::attention::attend`] cuts a call into work units ([`Plan`]), and the output
//! pieces of each.

/// Scores [`Plan::new`] gives a unit at most (its query rows × the keys they see), except a
/// one-token unit: bounds how many query tokens one unit batches at a long context.
/// `attention_panels::whole_panels` may go past it, by less than twice.
pub(super) const UNIT_SCORES: usize = 1 << 17;
/// Most query tokens one unit batches.
pub(super) const MAX_UNIT_TOKENS: usize = 16;
/// Units per thread a multi-token step of K/V read in place (F32) is cut into. One
/// unit per thread lost to the former per-token split at ctx 512, t = 5..8 (1.3-1.5x),
/// because a single slow thread sets the step's time; 4 a thread matched it.
pub(super) const IN_PLACE_UNITS_PER_THREAD: usize = 4;

/// How [`super::attention::attend`] cuts its work: units of `tokens` consecutive query tokens × one K/V
/// head × `rows` of that head's query heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Plan {
    pub tokens: usize,
    pub rows: usize,
}

impl Plan {
    /// The plan for `tq` queries of `reps` heads per K/V head over `tk` keys and `hkv`
    /// K/V heads on `threads` threads: each group's heads split when the fewest units
    /// ([`MAX_UNIT_TOKENS`] tokens each) are fewer than the threads, then as many tokens
    /// per unit as [`UNIT_SCORES`] allows for the unit's own rows (blocks evened out),
    /// then the token blocks made finer until each thread has `units_per_thread` units
    /// (a one-token step keeps one).
    pub(super) fn new((tq, reps, tk, hkv): (usize, usize, usize, usize), threads: usize, units_per_thread: usize) -> Self {
        let (reps, hkv, tq) = (reps.max(1), hkv.max(1), tq.max(1));
        let split = threads.div_ceil(tq.div_ceil(MAX_UNIT_TOKENS) * hkv).clamp(1, reps);
        let rows = reps.div_ceil(split);
        let most = (UNIT_SCORES / (rows * tk).max(1)).clamp(1, MAX_UNIT_TOKENS);
        let mut blocks = tq.div_ceil(most);
        // Slack: finer token blocks until there are `units_per_thread` units a thread.
        blocks = blocks.max((threads * units_per_thread).div_ceil(reps.div_ceil(rows) * hkv)).min(tq);
        Plan { tokens: tq.div_ceil(blocks), rows }
    }
}

/// A unit's share of one (token, K/V head) group: query heads `r0..` of token `t`.
pub(super) struct Piece<'o> {
    /// (K/V head, token block, head chunk): the unit it belongs to.
    pub(super) unit: (usize, usize, usize),
    pub(super) t: usize,
    pub(super) r0: usize,
    pub(super) out: &'o mut [f32],
}

/// The pieces of `out`, `tq` tokens × `hkv` K/V heads × `reps` query heads of `d`: unit by
/// unit, in token order within each.
pub(super) fn in_unit_order(out: &mut [f32], plan: Plan, (tq, hkv, reps): (usize, usize, usize), d: usize) -> Vec<Piece<'_>> {
    let chunks = reps.div_ceil(plan.rows);
    let mut parts: Vec<_> = out.chunks_mut(reps * d).flat_map(|group| group.chunks_mut(plan.rows * d)).map(Some).collect();
    let mut pieces = Vec::with_capacity(parts.len());
    for h in 0..hkv {
        for (b, t0) in (0..tq).step_by(plan.tokens).enumerate() {
            for c in 0..chunks {
                for t in t0..(t0 + plan.tokens).min(tq) {
                    let out = parts[(t * hkv + h) * chunks + c].take().expect("each piece is in one unit");
                    pieces.push(Piece { unit: (h, b, c), t, r0: c * plan.rows, out });
                }
            }
        }
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_the_pieces_come_in_unit_and_token_order_without_a_sort() {
        // regression: the pieces were pushed in output order and sorted by (unit, token) on
        // the calling thread while every worker waited.
        let d = 2;
        for (tq, hkv, reps, tokens, rows) in [(1, 8, 2, 1, 2), (1, 2, 5, 1, 2), (129, 8, 2, 16, 2), (7, 3, 4, 3, 1), (20, 2, 3, 16, 2)] {
            let mut out: Vec<f32> = (0..tq * hkv * reps * d).map(|i| i as f32).collect();
            let pieces = in_unit_order(&mut out, Plan { tokens, rows }, (tq, hkv, reps), d);
            let keys: Vec<_> = pieces.iter().map(|p| (p.unit, p.t)).collect();
            let mut want = keys.clone();
            want.sort_unstable();
            want.dedup();
            assert_eq!(keys, want, "tq={tq}: sorted, none twice");
            assert_eq!(pieces.iter().map(|p| p.out.len()).sum::<usize>(), tq * hkv * reps * d, "tq={tq}: all of the output");
            for p in &pieces {
                assert_eq!((p.unit.1, p.r0), (p.t / tokens, p.unit.2 * rows));
                assert_eq!(p.out[0], (((p.t * hkv + p.unit.0) * reps + p.r0) * d) as f32, "the piece is its own rows");
            }
        }
    }
}
