//! A unit of [`super::attention`] over F32 K/V, several query rows per kernel call
//! (`simd::prefill::AttnRows`): each key row is dotted with all the unit's queries at
//! once, and the output rows are summed [`ADD_ROWS`] at a time in registers. The kernels
//! give the per-pair loop's bits (`dot_f32`, and `axpy` in key order, zero weights
//! skipped), so a row is the same whether its unit came here or not.

use std::cell::Cell;

use super::attention::{key_runs, Piece};
use super::attention_prefetch::prefetch_ahead;
use crate::scratch;
use crate::simd::prefill::{self, AttnRows, ADD_ROWS};

/// The level's kernels for a unit of `n_rows` query rows, if it has them and the unit has
/// their `min_rows`, a decode step's rows (its query heads per K/V head) as a prefill's. That
/// is 2 on every level timed. On AVX2, one Core Ultra 7 165H in one round under desktop load,
/// ns per (query, key), per pair → here: 2 rows 16.0 → 11.6 at 512 keys and 28.3 → 21.5 at 2048,
/// 4 rows 16.5 → 9.7 and 22.1 → 13.2 (`super::prefill_sizes_tests`). One-token attention, 32 query heads of 128 on an F32 cache, µs per
/// pair → here (Attention A/B, run 51759116307, 4 threads, medians of 7 interleaved rounds):
///
/// | rows | keys | Xeon 6975P-C | Neoverse N2 |
/// |---|---|---|---|
/// | 4 | 512 | 273 → 164 | 239 → 126 |
/// | 4 | 4096 | 1964 → 1099 | 2086 → 1048 |
/// | 2 | 512 | 399 → 254 | 300 → 259 |
/// | 2 | 4096 | 2614 → 1734 | 2726 → 2397 (ranges overlap) |
///
/// One row gains at 512 keys (468 → 398, 416 → 335) but at 4096 its ranges overlap on both
/// CPUs at 2 threads, so it stays on the per-pair loop. The V rows are not prefetched here:
/// run 51757400655 timed that too, and it changed nothing.
pub(super) fn kernels(n_rows: usize) -> Option<AttnRows> {
    prefill::active().attn.filter(|a| n_rows >= a.min_rows)
}

/// Keys whose V rows meet every output row before the next ones are read, so a long
/// context's V rows are fetched once per unit rather than once per [`ADD_ROWS`] rows.
/// From 32 to 512 the size changes little: 8 rows over 2048 keys take 4.9 / 4.6 / 4.5 / 4.4 /
/// 4.5 ns at 32 / 64 / 128 / 256 / 512 on EPYC 9V45, 23.1 / 23.2 / 23.4 / 23.5 / 24.0 on
/// Neoverse N2 (run 51751211509; `super::prefill_sizes_tests` prints the table).
pub(super) const KEY_BLOCK: usize = 128;

thread_local! {
    /// One unit's query rows, back to back.
    static QUERIES: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
    /// One key's dots with them.
    static DOTS: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

/// `put(r, s, dot_f32(key s, query r))` for every key `s` that row `r` sees. `rows` are
/// `attention::attend_unit`'s `(first query value, keys seen, first key in its window)`;
/// key `s` of K/V head `h` of `hkv` is row `s · hkv + h` of `keys`.
pub(super) fn score(
    a: AttnRows,
    q: &[f32],
    rows: &[(usize, usize, usize)],
    (keys, h, hkv, d): (&[f32], usize, usize, usize),
    prefetch: bool,
    mut put: impl FnMut(usize, usize, f32),
) {
    let n = rows.len();
    scratch::with(&QUERIES, n * d, 0.0, |queries| {
        for (dst, row) in queries.chunks_exact_mut(d).zip(rows) {
            dst.copy_from_slice(&q[row.0..row.0 + d]);
        }
        scratch::with(&DOTS, n, 0.0, |dots| {
            for (seen, r0) in key_runs(rows) {
                let end = seen.end;
                for s in seen {
                    if prefetch {
                        prefetch_ahead(keys, (s, end, hkv, h), d);
                    }
                    let at = (s * hkv + h) * d;
                    (a.dots)(&keys[at..at + d], &queries[r0 * d..], &mut dots[r0..]);
                    for (r, &dot) in dots.iter().enumerate().skip(r0) {
                        put(r, s, dot);
                    }
                }
            }
        });
    });
}

/// `out[r] += Σ_s weights(r)[s] · value s` for every output row `r` of `pieces`, over the keys from `first` on (no row's window
/// starts before it), `BLOCK` keys at a time, in key order, zero weights skipped; the V rows are laid out as
/// [`score`]'s keys.
pub(super) fn accumulate<'w, const BLOCK: usize>(a: AttnRows, pieces: &mut [Piece<'_>], first: usize, weights: impl Fn(usize) -> &'w [f32], (values, h, hkv, d): (&[f32], usize, usize, usize)) {
    let n_rows = pieces.iter().map(|p| p.out.len() / d).sum::<usize>();
    let n_keys = (0..n_rows).map(|r| weights(r).len()).max().unwrap_or(0);
    for s0 in (first..n_keys).step_by(BLOCK) {
        let mut outs = pieces.iter_mut().flat_map(|p| p.out.chunks_mut(d));
        for r0 in (0..n_rows).step_by(ADD_ROWS) {
            let n = (n_rows - r0).min(ADD_ROWS);
            let mut block: [&mut [f32]; ADD_ROWS] = core::array::from_fn(|_| outs.next().unwrap_or_default());
            let mut ws: [&[f32]; ADD_ROWS] = [&[]; ADD_ROWS];
            for (i, w) in ws[..n].iter_mut().enumerate() {
                let row = weights(r0 + i);
                *w = &row[s0.min(row.len())..(s0 + BLOCK).min(row.len())];
            }
            (a.add_rows)(&mut block[..n], &ws[..n], &values[(s0 * hkv + h) * d..], hkv * d);
        }
    }
}

/// The rows of K/V head `h` of `hkv` in `x`, K or V rows of `d` laid out as [`score`]'s keys.
#[cfg(test)]
pub(super) fn head_rows(x: &[f32], (h, hkv, d): (usize, usize, usize)) -> Vec<f32> {
    x.chunks_exact(d).skip(h).step_by(hkv).flatten().copied().collect()
}

#[cfg(test)]
mod tests {
    use super::super::attention::{attention_rows, Plan, IN_PLACE_UNITS_PER_THREAD, MAX_UNIT_TOKENS};
    use super::*;
    use bfi_gguf::synthetic_floats;

    #[test]
    fn regression_a_prefills_blocked_attention_equals_one_token_at_a_time_bit_for_bit() {
        // regression: a prefill unit over F32 K/V ran one dot and one axpy per (query,
        // key); it now runs several query rows per pass. Every token must keep the bits of
        // the per-pair loop, which a unit of one query row runs at any thread count (one token,
        // one query head over its K/V head alone): whole and odd head widths, more keys than
        // one key block, units of every fill, and scores spread far enough that some
        // softmax weights underflow to 0 and are skipped.
        for (tq, hq, hkv, d, spread) in [
            (3 * MAX_UNIT_TOKENS + 5, 4, 2, 128, 1.0),
            (KEY_BLOCK + 9, 4, 2, 64, 6.0),
            (MAX_UNIT_TOKENS + 3, 6, 2, 40, 1.0),
            (33, 3, 3, 100, 1.0),
            (20, 4, 1, 7, 1.0),
        ] {
            let q: Vec<f32> = synthetic_floats(tq * hq * d, 41).iter().map(|x| x * spread).collect();
            let k: Vec<f32> = synthetic_floats(tq * hkv * d, 42).iter().map(|x| x * spread).collect();
            let v = synthetic_floats(tq * hkv * d, 43);
            let all = attention_rows(&q, &k, &v, (tq, hq, d), (tq, hkv), true);
            assert!(kernels(1).is_none(), "the reference is the per-pair loop");
            let heads: Vec<_> = (0..hkv).map(|h| (head_rows(&k, (h, hkv, d)), head_rows(&v, (h, hkv, d)))).collect();
            for (i, (row, query)) in all.chunks_exact(d).zip(q.chunks_exact(d)).enumerate() {
                let (t, h) = (i / hq, i % hq);
                let (k, v) = &heads[h / (hq / hkv)];
                let one = attention_rows(query, &k[..(t + 1) * d], &v[..(t + 1) * d], (1, 1, d), (t + 1, 1), true);
                let same = row.iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "tq={tq} d={d}: token {t}, head {h}");
            }
        }
    }

    #[test]
    fn regression_a_decode_unit_comes_here_from_the_levels_min_rows() {
        // regression: a one-token step ran one dot and one axpy per pair whatever its rows.
        let min_rows = prefill::active().attn.map_or(usize::MAX, |a| a.min_rows);
        assert!(min_rows == 2 || min_rows == usize::MAX, "timed: 2 rows; not timed: the per-pair loop");
        // Query heads per K/V head, K/V heads: Qwen3-0.6B's step and larger groups.
        for (reps, hkv, rows) in [(2, 8, 2), (4, 8, 4), (32, 1, 4)] {
            for tk in [512, 4096] {
                let plan = Plan::new((1, reps, tk, hkv), 8, IN_PLACE_UNITS_PER_THREAD);
                assert_eq!(plan, Plan { tokens: 1, rows }, "{reps} heads over each of {hkv}");
                assert_eq!(kernels(plan.rows).is_some(), min_rows == 2, "{reps} heads over each of {hkv}, {tk} keys");
            }
        }
        assert!(kernels(1).is_none());
    }
}
