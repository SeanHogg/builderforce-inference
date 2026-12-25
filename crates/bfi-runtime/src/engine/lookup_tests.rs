//! The index proposes exactly what scanning the context backward proposed.

use super::*;
use crate::test_work::{add, count, time_pairs, Gen, Work};

/// The proposal as it was: compare the tail with every earlier position, newest first.
fn backward_scan(ctx: &[u32], k: usize, ngram_max: usize, ngram_min: usize) -> Vec<u32> {
    if k == 0 {
        return Vec::new();
    }
    let len = ctx.len();
    for n in (ngram_min.max(1)..=ngram_max).rev() {
        if len < n + 1 {
            continue;
        }
        let tail = &ctx[len - n..];
        for start in (0..len - n).rev() {
            add(Work::Looked, 1);
            if &ctx[start..start + n] == tail {
                let from = start + n;
                let to = (from + k).min(len);
                if from < to {
                    return ctx[from..to].to_vec();
                }
            }
        }
    }
    Vec::new()
}

#[test]
fn regression_a_growing_context_gets_the_drafts_of_a_backward_scan() {
    let mut g = Gen::new(0x9A11);
    let mut hits = 0;
    for _ in 0..400 {
        let vocab = *g.pick(&[1, 2, 4, 30]);
        let (max, min) = *g.pick(&[(3, 2), (1, 1), (4, 0), (2, 3), (5, 1)]);
        let (mut index, mut ctx) = (LookupIndex::default(), Vec::new());
        for _ in 0..80 {
            // One token, or several when a speculative pass had drafts accepted.
            ctx.extend((0..g.below(4)).map(|_| g.below(vocab) as u32));
            let k = g.below(6);
            let want = backward_scan(&ctx, k, max, min);
            hits += usize::from(!want.is_empty());
            assert_eq!(index.draft(&ctx, k, max, min), want, "k={k} n={max}..{min} {ctx:?}");
        }
    }
    assert!(hits > 1_000);
}

#[test]
fn regression_ngrams_that_share_a_key_do_not_hide_each_other() {
    let mut g = Gen::new(3);
    for key in [(|_| 0) as fn(&[u32]) -> u64, |gram| u64::from(gram[0] % 2)] {
        let (mut grams, mut ctx) = (Grams::new(2, key), vec![0u32, 1]);
        for _ in 0..300 {
            ctx.push(g.below(5) as u32);
            let tail = &ctx[ctx.len() - 2..];
            let want = (0..ctx.len() - 2).rev().find(|&s| &ctx[s..s + 2] == tail);
            assert_eq!(grams.last_before_tail(&ctx), want);
        }
    }
}

/// A context whose last n-gram is new, the scan's worst case.
fn no_repeat(n: usize) -> Vec<u32> {
    (0..n as u32).collect()
}

#[test]
fn a_step_looks_at_its_own_tokens_not_the_context() {
    for n in [100, 1_000, 10_000] {
        let ctx = no_repeat(n + 1);
        let mut index = LookupIndex::default();
        index.draft(&ctx[..n], 4, 3, 2);
        let (_, after) = count(Work::Looked, || index.draft(&ctx, 4, 3, 2));
        let (_, before) = count(Work::Looked, || backward_scan(&ctx, 4, 3, 2));
        println!("COUNT P1 positions per step, context {n}: before {before} after {after}");
        assert_eq!(after, 2, "one new start for each of the two lengths");
        assert_eq!(before as usize, 2 * n - 3);
    }
}

#[test]
#[ignore = "prints a timing table"]
fn timing_lookup() {
    for n in [1_000, 10_000] {
        let ctx = no_repeat(n + 200);
        time_pairs(
            &format!("P1 200 steps after a {n}-token prompt (index built inside)"),
            || (n..n + 200).for_each(|i| drop(std::hint::black_box(backward_scan(&ctx[..i], 4, 3, 2)))),
            || {
                let mut index = LookupIndex::default();
                (n..n + 200).for_each(|i| drop(std::hint::black_box(index.draft(&ctx[..i], 4, 3, 2))));
            },
        );
    }
}
