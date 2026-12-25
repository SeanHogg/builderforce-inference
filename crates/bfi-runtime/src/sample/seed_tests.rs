//! The draws: never a token of no weight, spread from any seed, fresh without one.

use std::collections::HashSet;

use super::*;

#[test]
fn regression_a_draw_never_picks_a_weight_of_zero() {
    // regression: a draw of exactly 0 picked the first id, whatever it weighed, and one that
    // rounding pushed past the sum picked the last.
    let vals = [(0, 0.0), (1, 0.5), (2, 0.0), (3, 0.5), (4, 0.0)];
    for (u, want) in [(0.0, 1), (0.25, 1), (0.75, 3), (0.999_999, 3), (1.0, 3), (1.1, 3)] {
        assert_eq!(draw(&vals, weight(&vals), u), Some(want), "u = {u}");
    }
    for none in [&[][..], &[(0, 0.0), (1, 0.0)]] {
        assert_eq!((draw(none, 0.0, 0.0), draw(none, 0.0, 0.9)), (None, None));
    }
}

#[test]
fn regression_a_grammar_that_forbids_id_0_never_returns_it() {
    // Neither top-k nor top-p: nothing takes the ids of no weight out of the candidates.
    let p = SampleParams { temperature: 0.8, grammar: Some("root ::= id(3) | id(5)".into()), ..Default::default() };
    let logits = [9.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let Target::Weights(vals, sum) = target(&logits, &[], &p) else { panic!("two ids to draw from") };
    assert_eq!(vals[0], (0, 0.0), "id 0 is a candidate");
    // regression: the smallest draw picked it.
    for (u, id) in [(0.0, 3), (0.25, 3), (0.75, 5), (0.999_999, 5)] {
        assert_eq!(draw(&vals, sum, u), Some(id), "u = {u}");
    }
}

#[test]
fn regression_small_seeds_spread_their_first_draws() {
    // regression: seeds 1 to 1023 all drew exactly 0.
    let firsts: Vec<f32> = (0..200).map(|seed| Rng(seed).f32()).collect();
    for (i, a) in firsts[..3].iter().enumerate() {
        assert!(*a > 0.0 && firsts[..i].iter().all(|b| (a - b).abs() > 0.01), "{:?}", &firsts[..3]);
    }
    let mut tenths = [0; 10];
    firsts.iter().for_each(|u| tenths[(u * 10.0) as usize] += 1);
    assert!(tenths.iter().all(|&n| (8..=35).contains(&n)), "200 draws by tenth: {tenths:?}");
}

#[test]
fn a_fresh_seed_is_another_one_at_every_call() {
    let seeds: HashSet<u64> = (0..100).map(|_| fresh_seed()).collect();
    assert_eq!(seeds.len(), 100);
}

#[test]
fn a_request_seed_is_any_integer_of_64_bits() {
    let seed = |json: &str| serde_json::from_str::<RequestSeed>(json).unwrap().integer();
    let good = [
        ("7", 7),
        ("-1", -1),
        ("1.0", 1),
        ("-2e3", -2_000),
        ("-9223372036854775808", i128::from(i64::MIN)),
        ("18446744073709551615", i128::from(u64::MAX)),
    ];
    for (json, want) in good {
        assert_eq!(seed(json), Ok(want), "{json}");
    }
    for bad in ["1.5", "18446744073709551616", "-9223372036854775809e1", "1e300", r#""7""#, "true", "[]"] {
        assert!(seed(bad).unwrap_err().starts_with("seed must be an integer"), "{bad}");
    }
}

#[test]
fn regression_the_same_hasher_keys_give_other_seeds_with_other_entropy() {
    // regression: in a browser the keys repeat after a page load, and the seeds with them.
    let page = |entropy| (0..100).map(|keys| super::seed::mixed_seed(keys, entropy)).collect::<HashSet<u64>>();
    assert_eq!(page(1), page(1));
    assert!(page(1 << 40).is_disjoint(&page(2 << 40)));
}
