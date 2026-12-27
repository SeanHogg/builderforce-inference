//! `target` orders only what it keeps, and gives bit for bit what full sorts gave.

use std::panic::{catch_unwind, AssertUnwindSafe};

use super::*;
use crate::test_work::{count, time_pairs, Gen, Work};

#[path = "target_reference.rs"]
mod reference;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    /// Distinct values.
    Spread,
    /// A few levels: ties everywhere.
    Ties,
    /// Nearly uniform: a nucleus of most of the vocabulary.
    Flat,
    /// Constrained: most tokens at -inf.
    Masked,
    AllMasked,
    /// NaN and infinities among ordinary values.
    Broken,
}

const SHAPES: [Shape; 6] = [Shape::Spread, Shape::Ties, Shape::Flat, Shape::Masked, Shape::AllMasked, Shape::Broken];

fn random_logits(g: &mut Gen, shape: Shape, v: usize) -> Vec<f32> {
    (0..v)
        .map(|_| match shape {
            Shape::Spread => g.unit() * 30.0 - 15.0,
            Shape::Ties => g.below(4) as f32 - 1.0,
            Shape::Flat => g.unit() * 0.01,
            Shape::Masked if g.below(10) != 0 => f32::NEG_INFINITY,
            Shape::Masked => g.unit() * 5.0,
            Shape::AllMasked => f32::NEG_INFINITY,
            Shape::Broken => match g.below(12) {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => g.unit() * 5.0,
            },
        })
        .collect()
}

fn random_params(g: &mut Gen, v: usize) -> SampleParams {
    let ks = [0, 0, 1, 2, 40, 127, 128, 129, v as i32 - 1, v as i32, v as i32 + 1, -1];
    SampleParams {
        temperature: *g.pick(&[0.0, 0.1, 0.8, 1.0, 5.0]),
        top_k: *g.pick(&ks),
        top_p: *g.pick(&[1.0, 1.0, 0.0, -1.0, 0.1, 0.5, 0.9, 0.95, 0.999_999]),
        min_p: *g.pick(&[0.0, 0.0, 0.05, 0.5, 1.5]),
        repeat_penalty: *g.pick(&[1.0, 1.1, 0.5]),
        presence_penalty: *g.pick(&[0.0, 0.5, -0.3]),
        grammar: g.pick(&[None, None, None, Some("root ::= id(1) | id(3) | id(7)")]).map(String::from),
        ..SampleParams::default()
    }
}

/// A target with its weights as bits, so NaN equals itself and -0 differs from 0.
fn as_bits(t: Target) -> (Option<u32>, Vec<(u32, u32)>) {
    match t {
        Target::Token(id) => (Some(id), Vec::new()),
        Target::Weights(w, _) => (None, w.into_iter().map(|(id, p)| (id, p.to_bits())).collect()),
    }
}

#[test]
fn regression_sparse_greedy_matches_the_vocabulary_scan_even_in_reverse_id_order() {
    let p = SampleParams {
        grammar: Some("root ::= id(3) | id(1) | id(3) | id(4294967295)".into()),
        ..SampleParams::default()
    };
    let values = [f32::NAN, f32::NEG_INFINITY, -1.0, -0.0, 0.0, 1.0, f32::INFINITY];
    for left in values {
        for right in values {
            let logits = [f32::INFINITY, left, 9.0, right];
            let expected = reference::target(&logits, &[], &p);
            assert_eq!(target(&logits, &[], &p), expected);
            // Exercise descending ties regardless of the hash seed.
            let reverse = [(3, right), (1, left)].into_iter();
            assert_eq!(Target::Token(best_allowed(reverse)), expected);
        }
    }
    for logits in [&[][..], &[10.0]] {
        assert_eq!(target(logits, &[], &p), Target::Token(0));
    }
}

#[test]
fn regression_greedy_and_the_decode_mask_look_up_each_distinct_allowed_id_once() {
    for size in [16, 151_936] {
        let mut logits = vec![99.0; size];
        logits[1] = -0.0;
        logits[size - 1] = 7.0;
        let p = SampleParams {
            grammar: Some(format!("root ::= id(1) | id({}) | id(1)", size - 1)),
            ..SampleParams::default()
        };
        let (choice, lookups) = count(Work::AllowedId, || target(&logits, &[1], &p));
        assert_eq!(choice, Target::Token((size - 1) as u32));
        assert_eq!(lookups, 2);

        let (filtered, lookups) = count(Work::AllowedId, || masked(&logits, &[], &p, || unreachable!()));
        assert_eq!(lookups, 2);
        assert_eq!(filtered[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(filtered[size - 1], 7.0);
        assert_eq!(filtered.iter().filter(|&&v| v != f32::NEG_INFINITY).count(), 2);
    }
}

#[test]
fn regression_the_target_is_bit_identical_to_full_sorts() {
    let mut g = Gen::new(0x5A3F);
    let (mut panics, mut replaced) = (0, 0);
    for round in 0..6000 {
        let shape = SHAPES[round % SHAPES.len()];
        let v = *g.pick(&[1, 2, 5, 40, 129, 700, 1500]);
        let logits = random_logits(&mut g, shape, v);
        // Repeats, and ids past the vocabulary.
        let prev: Vec<u32> = (0..g.below(30)).map(|_| g.below(v + 3) as u32).collect();
        let p = random_params(&mut g, v);
        let run = |f: fn(&[f32], &[u32], &SampleParams) -> Target| {
            catch_unwind(AssertUnwindSafe(|| as_bits(f(&logits, &prev, &p)))).ok()
        };
        let (want, got) = (run(reference::target), run(target));
        // Mixed NaN weights have no total order, which the standard sort may refuse.
        assert!(want.is_some() || shape == Shape::Broken);
        panics += usize::from(want.is_none());
        // Where the softmax itself gave NaN, `target` gives weights without any instead
        // (`nonfinite_tests`).
        let uncut = SampleParams { top_k: 0, top_p: 1.0, min_p: 0.0, ..p.clone() };
        if matches!(reference::target(&logits, &prev, &uncut), Target::Weights(w, _) if w.iter().any(|w| w.1.is_nan())) {
            let (_, weights) = got.expect("NaN logits do not panic");
            assert!(weights.iter().all(|w| f32::from_bits(w.1).is_finite()), "{shape:?} v={v} {p:?}");
            replaced += 1;
            continue;
        }
        assert_eq!(got, want, "{shape:?} v={v} prev={prev:?} {p:?}");
        if want.is_some() {
            for seed in 0..3 {
                let p = SampleParams { seed, ..p.clone() };
                let old = match reference::target(&logits, &prev, &p) {
                    Target::Token(id) => id,
                    Target::Weights(w, sum) => draw(&w, sum, Rng(seed).f32()).expect("a weight above 0"),
                };
                assert_eq!(sample(&logits, &prev, &p), old);
            }
        }
    }
    println!("inputs whose softmax gave NaN: {replaced}, of which the standard sort refused {panics}");
    assert!(replaced < 3_000, "at least half of the inputs are held to the reference: {replaced}");
}

#[test]
fn empty_logits_are_token_zero() {
    assert_eq!(target(&[], &[1], &SampleParams { temperature: 1.0, ..Default::default() }), Target::Token(0));
}

#[test]
fn a_penalty_reads_the_history_once() {
    let logits = vec![1.0; 5_000];
    let p = SampleParams { repeat_penalty: 1.1, presence_penalty: 0.2, ..Default::default() };
    for n in [100usize, 1_000, 10_000] {
        let prev: Vec<u32> = (0..n as u32).map(|i| i % 6_000).collect();
        let (_, after) = count(Work::Penalised, || target(&logits, &prev, &p));
        let (_, before) = count(Work::Penalised, || reference::target(&logits, &prev, &p));
        println!("COUNT S3 ids hashed or checked, V=5000, history {n}: before {before} after {after}");
        assert_eq!(after, n as u64);
        assert_eq!(before, 2 * (n as u64 + 5_000));
    }
}

fn filters() -> [(&'static str, SampleParams); 3] {
    let base = SampleParams { temperature: 0.8, ..Default::default() };
    [
        ("S1 top-k 40", SampleParams { top_k: 40, ..base.clone() }),
        ("S2 top-p 0.9", SampleParams { top_p: 0.9, ..base.clone() }),
        ("S1+S2 top-k 40, top-p 0.9", SampleParams { top_k: 40, top_p: 0.9, ..base }),
    ]
}

#[test]
fn a_cut_compares_each_candidate_a_few_times_not_log_v_times() {
    let mut g = Gen::new(11);
    for v in [100usize, 1_000, 10_000, 100_000] {
        let logits = random_logits(&mut g, Shape::Spread, v);
        for (name, p) in filters() {
            let (_, after) = count(Work::Compared, || target(&logits, &[], &p));
            let (_, before) = count(Work::Compared, || reference::target(&logits, &[], &p));
            println!("COUNT {name}, comparisons, V={v}: before {before} after {after}");
            if v >= 10_000 {
                // One selection is about 2 comparisons a candidate. This nucleus (about 6 % of
                // the candidates) takes at most three, and orders a chunk of about 8,192.
                let selections = if p.top_k > 0 { 1 } else { 3 };
                assert!(after < 3 * selections * v as u64, "{name}: {after} comparisons for {v} candidates");
                assert!(before > 13 * v as u64, "{name}: {before}");
            }
        }
    }
}

#[test]
#[ignore = "prints a timing table"]
fn timing_target() {
    let mut g = Gen::new(12);
    let logits = random_logits(&mut g, Shape::Spread, 150_000);
    let prev: Vec<u32> = (0..4_000).map(|_| g.below(150_000) as u32).collect();
    let penalty = SampleParams { repeat_penalty: 1.1, presence_penalty: 0.2, ..Default::default() };
    let min_p = SampleParams { temperature: 0.8, min_p: 0.05, ..Default::default() };
    let mut cases = filters().to_vec();
    cases.push(("S3 both penalties, history 4000", penalty));
    cases.push(("S4 temperature + min-p", min_p));
    cases.push(("plain greedy (unchanged path)", SampleParams::default()));
    cases.push(("S2 top-p 0.9 over flat logits (worst case)", filters()[1].1.clone()));
    let flat = random_logits(&mut g, Shape::Flat, 150_000);
    for (name, p) in cases {
        let logits = if name.contains("flat") { &flat } else { &logits };
        let prev: &[u32] = if name.starts_with("S3") { &prev } else { &[] };
        time_pairs(
            &format!("{name}, V=150000"),
            || {
                std::hint::black_box(reference::target(logits, prev, &p));
            },
            || {
                std::hint::black_box(target(logits, prev, &p));
            },
        );
    }
}
