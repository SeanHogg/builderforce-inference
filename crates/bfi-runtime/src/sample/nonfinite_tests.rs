//! Logits a softmax cannot weigh (NaN, all at -inf) and temperatures that overflow it.

use super::*;
use crate::test_work::Gen;

/// The parameters that order the weights: top-k, top-p, both, and neither.
fn cuts(temperature: f32) -> [SampleParams; 4] {
    [(0, 1.0), (40, 1.0), (0, 0.9), (40, 0.9)].map(|(top_k, top_p)| SampleParams { temperature, top_k, top_p, ..Default::default() })
}

fn greedy(logits: &[f32]) -> u32 {
    sample(logits, &[], &SampleParams::default())
}

#[test]
fn regression_a_tiny_temperature_is_the_argmax() {
    // regression: logits over 1e-38 overflowed to infinity, every weight became NaN, and
    // the draw returned an arbitrary id.
    let mut g = Gen::new(3);
    let logits: Vec<f32> = (0..1_000).map(|_| g.unit() * 30.0 - 15.0).collect();
    for p in cuts(1e-38) {
        assert_eq!(target(&logits, &[], &p), Target::Token(greedy(&logits)), "{p:?}");
    }
    // The penalties still count: they apply before the temperature.
    let p = SampleParams { presence_penalty: 5.0, top_p: 0.9, ..cuts(1e-38)[0].clone() };
    assert_eq!(sample(&[9.0, 8.0], &[0], &p), 1);
}

#[test]
fn regression_nan_logits_weigh_nothing_and_never_reach_the_sort() {
    // regression: one NaN logit made every weight unnormalised or NaN, and the sort may
    // panic on an order that is not total.
    let mut g = Gen::new(4);
    for round in 0..200u64 {
        let logits: Vec<f32> = (0..700).map(|_| if g.below(3) == 0 { f32::NAN } else { g.unit() * 5.0 }).collect();
        let clean: Vec<f32> = logits.iter().map(|&l| if l.is_nan() { f32::NEG_INFINITY } else { l }).collect();
        for p in cuts(0.8) {
            let p = SampleParams { seed: round, ..p };
            assert_eq!(target(&logits, &[], &p), target(&clean, &[], &p), "{p:?}");
            assert!(!logits[sample(&logits, &[], &p) as usize].is_nan(), "{p:?}");
        }
    }
}

#[test]
fn regression_with_everything_masked_every_temperature_is_greedy() {
    for logits in [vec![f32::NEG_INFINITY; 300], vec![f32::NAN; 300]] {
        for p in cuts(0.8).into_iter().chain(cuts(1e-38)) {
            assert_eq!(sample(&logits, &[], &p), greedy(&logits), "{p:?}");
        }
    }
}

#[test]
fn a_grammar_that_allows_every_id_gives_the_target_of_none() {
    let mut g = Gen::new(5);
    let logits: Vec<f32> = (0..500).map(|_| g.unit() * 30.0 - 15.0).collect();
    let every_id = (0..logits.len()).map(|id| format!("id({id})")).collect::<Vec<_>>().join(" | ");
    let grammar = Some(format!("root ::= {every_id}"));
    for p in cuts(0.0).into_iter().chain(cuts(0.8)) {
        for min_p in [0.0, 0.05, 1.5] {
            for prev in [&[][..], &[3, 4, 3]] {
                let p = SampleParams { min_p, repeat_penalty: 1.1, ..p.clone() };
                let constrained = SampleParams { grammar: grammar.clone(), ..p.clone() };
                assert_eq!(target(&logits, prev, &constrained), target(&logits, prev, &p), "{p:?}");
            }
        }
    }
}
