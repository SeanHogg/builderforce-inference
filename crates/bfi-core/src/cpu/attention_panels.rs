//! A unit of [`super::attention`] over F32 K/V as panels of [`PANEL_ROWS`] query rows
//! (`simd::prefill::AttnPanels`): its scores stay key by key with the rows side by side from
//! the dot to the last sum. A row's float operations and their order are the per-pair
//! loop's, so its bits do not depend on which path its unit took. A key a row does not see
//! scores -inf there: it weighs 0, adds that 0 to the row's running sum, and is skipped.

use std::cell::Cell;

use super::attention::{Piece, Plan, MAX_UNIT_TOKENS};
use super::attention_blocks::KEY_BLOCK;
use crate::scratch;
use crate::simd::prefill::{self, AttnPanels, Lanes, PANEL_ROWS};

thread_local! {
    /// One panel's queries, packed.
    static PANEL: Cell<Vec<Lanes>> = const { Cell::new(Vec::new()) };
    /// One unit's scores: panel by panel, each its keys in order.
    static SCORES: Cell<Vec<Lanes>> = const { Cell::new(Vec::new()) };
}

/// The level's kernels for a unit of `n_rows` query rows of `d`, if it has them and its
/// panels hold `min_rows` rows each on average. A unit with fewer, such as every decode
/// step's or one of 17 rows, stays whole on `attention_blocks` or the per-pair loop.
pub(super) fn kernels(n_rows: usize, d: usize) -> Option<&'static AttnPanels> {
    prefill::active().panels.as_ref().filter(|p| n_rows > 0 && n_rows >= p.min_rows * n_rows.div_ceil(PANEL_ROWS) && d.is_multiple_of(p.step))
}

/// `plan.tokens` for a call over F32 K/V of heads of `d`: raised to the next count whose rows
/// fill whole panels, where a unit has a panel's rows at all and stays under twice its size. (129 tokens of 2 query heads a
/// K/V head were 8 units of 15 tokens and one of 9; they are 8 of 16 and one of 1.)
pub(super) fn whole_panels(plan: Plan, d: usize) -> usize {
    match kernels(PANEL_ROWS, d) {
        Some(p) if plan.tokens * plan.rows >= p.min_rows => {
            (plan.tokens..(2 * plan.tokens).min(MAX_UNIT_TOKENS + 1)).find(|t| (t * plan.rows).is_multiple_of(PANEL_ROWS)).unwrap_or(plan.tokens)
        }
        _ => plan.tokens,
    }
}

/// The unit's output rows. `rows` are `attention::attend_unit`'s `(first query value, keys
/// seen, first key in its window)`, neither of the last two shrinking along them; key `s` of
/// K/V head `h` of `hkv` is row `s · hkv + h` of `keys` and of `values`.
pub(super) fn attend(
    p: &AttnPanels,
    pieces: &mut [Piece<'_>],
    q: &[f32],
    rows: &[(usize, usize, usize)],
    (keys, values): (&[f32], &[f32]),
    (h, hkv, d): (usize, usize, usize),
    scale: f32,
) {
    let (stride, at) = (hkv * d, |s: usize| (s * hkv + h) * d);
    let (Some(first), Some(last)) = (rows.first(), rows.last()) else { return };
    // Every panel holds the unit's whole key range, so key s is entry s - from of each.
    let (from, n_keys) = (first.2, last.1.saturating_sub(first.2));
    if n_keys == 0 {
        return;
    }
    scratch::with(&SCORES, rows.len().div_ceil(PANEL_ROWS) * n_keys, Lanes::ZERO, |scores| {
        scratch::with(&PANEL, d, Lanes::ZERO, |panel| {
            for (rows, scores) in rows.chunks(PANEL_ROWS).zip(scores.chunks_exact_mut(n_keys)) {
                use super::attention_prof as prof;
                let t = prof::now();
                prof::T[7].fetch_add(rows.iter().map(|r| (r.1 - r.2) as u64).sum(), std::sync::atomic::Ordering::Relaxed);
                let mut queries: [&[f32]; PANEL_ROWS] = [&[]; PANEL_ROWS];
                for (query, row) in queries.iter_mut().zip(rows) {
                    *query = &q[row.0..row.0 + d];
                }
                (p.pack)(&queries[..rows.len()], panel);
                prof::add(2, t);
                let t = prof::now();
                // Every key some row of this panel sees, then those a row of it does not.
                let seen = panel_keys(rows, from);
                if seen.is_empty() {
                    continue;
                }
                (p.score)(panel, &keys[at(from + seen.start)..], stride, scale, &mut scores[seen.clone()]);
                for r in 0..PANEL_ROWS {
                    let sees = rows.get(r).map_or(0..0, |row| row.2 - from..row.1 - from);
                    for s in (seen.start..sees.start.min(seen.end)).chain(sees.end.max(seen.start)..seen.end) {
                        scores[s].0[r] = f32::NEG_INFINITY;
                    }
                }
                prof::add(3, t);
                let t = prof::now();
                (p.softmax)(&mut scores[seen]);
                prof::add(4, t);
            }
        });
        let t = super::attention_prof::now();
        for s0 in (0..n_keys).step_by(KEY_BLOCK) {
            let mut outs = pieces.iter_mut().flat_map(|p| p.out.chunks_mut(d));
            for (rows, scores) in rows.chunks(PANEL_ROWS).zip(scores.chunks_exact(n_keys)) {
                let mut panel_outs: [&mut [f32]; PANEL_ROWS] = core::array::from_fn(|r| if r < rows.len() { outs.next().unwrap_or_default() } else { Default::default() });
                let seen = panel_keys(rows, from);
                let block = seen.start.max(s0)..seen.end.min(s0 + KEY_BLOCK);
                if !block.is_empty() {
                    (p.add)(&mut panel_outs[..rows.len()], &scores[block.clone()], &values[at(from + block.start)..], stride);
                }
            }
        }
        super::attention_prof::add(5, t);
    });
}

/// The keys, counted from key `from`, that some row of a panel sees.
fn panel_keys(rows: &[(usize, usize, usize)], from: usize) -> std::ops::Range<usize> {
    rows[0].2 - from..rows[rows.len() - 1].1 - from
}

#[cfg(test)]
#[path = "attention_panels_tests.rs"]
mod tests;
