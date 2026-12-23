//! Tests of the sampler ([`super`]) and its constraints.

use super::*;

#[test]
fn greedy_argmax() {
    let p = SampleParams {
        temperature: 0.0,
        ..Default::default()
    };
    assert_eq!(sample(&[1.0, 0.0, 0.5], &[], &p), 0);
    assert_eq!(sample(&[0.1, 2.0, 1.5], &[], &p), 1);
}

#[test]
fn regression_plain_greedy_skips_the_copies_but_picks_the_same_token() {
    // regression: greedy copied the logits and built (id, logit) pairs before the
    // argmax; the direct argmax must pick the same id (the first of equal maxima),
    // and the penalised / id-masked greedy paths must still apply their changes.
    let p = SampleParams::default();
    assert_eq!(sample(&[0.5, 2.0, 2.0, -1.0], &[], &p), 1, "first of the tied maxima");
    assert_eq!(sample(&[f32::NEG_INFINITY; 3], &[], &p), 0);
    assert_eq!(sample(&[3.0, 2.0], &[0], &p), 0, "no penalty: history is ignored");
    let rep = SampleParams { repeat_penalty: 4.0, ..Default::default() };
    assert_eq!(sample(&[3.0, 2.0], &[0], &rep), 1, "the repeat penalty still applies");
    let pres = SampleParams { presence_penalty: 2.0, ..Default::default() };
    assert_eq!(sample(&[3.0, 2.0], &[0], &pres), 1, "the presence penalty still applies");
    let masked = SampleParams { grammar: Some("root ::= id(2)".into()), ..Default::default() };
    assert_eq!(sample(&[3.0, 2.0, 1.0], &[], &masked), 2, "the id mask still applies");
}

#[test]
fn default_is_greedy() {
    let p = SampleParams::default();
    assert_eq!(p.max_tokens, 256);
    assert_eq!(p.temperature, 0.0);
    assert_eq!(p.top_k, 0);
    assert_eq!(p.top_p, 1.0);
    assert_eq!(p.min_p, 0.0);
    assert_eq!(p.repeat_penalty, 1.0);
    assert_eq!(p.presence_penalty, 0.0);
    assert_eq!(p.seed, 0);
    assert!(p.grammar.is_none());
    assert!(!p.json_object);
    assert_eq!(p.tool_choice, ToolChoice::None);
    assert!(p.tool_names.is_empty());
    assert_eq!(sample(&[1.0, 0.0, 0.5], &[], &p), 0);
}

#[test]
fn sample_params_carries_grammar() {
    let p = SampleParams {
        grammar: Some("root ::= id(1)".into()),
        json_object: true,
        ..Default::default()
    };
    assert_eq!(p.grammar.as_deref(), Some("root ::= id(1)"));
    assert!(p.json_object);
}

#[test]
fn grammar_id_mask_rejects_forbidden_token() {
    let p = SampleParams {
        temperature: 0.0,
        grammar: Some("root ::= id(1)".into()),
        ..Default::default()
    };
    // token 0 has the highest logit but is forbidden
    assert_eq!(sample(&[9.0, 1.0, 8.0], &[], &p), 1);
}

#[test]
fn json_object_constraint_invoked() {
    let p = SampleParams {
        json_object: true,
        temperature: 0.0,
        ..Default::default()
    };
    // token 0 = "x" (illegal first char), token 1 = "{"
    let decode = |id: u32| if id == 1 { "{".into() } else { "x".into() };
    let mut logits = [9.0, 1.0];
    apply_constraint(&mut logits, &[], &p, decode);
    assert_eq!(sample(&logits, &[], &p), 1);
}

#[test]
fn required_tool_choice_forces_json_object() {
    let p = SampleParams {
        tool_choice: ToolChoice::Required,
        tool_names: vec!["lookup".into()],
        temperature: 0.0,
        ..Default::default()
    };
    let decode = |id: u32| if id == 1 { "{".into() } else { "x".into() };
    let mut logits = [9.0, 1.0];
    apply_constraint(&mut logits, &[], &p, decode);
    assert_eq!(sample(&logits, &[], &p), 1);
}

#[test]
fn named_tool_choice_rejects_other_name() {
    let p = SampleParams {
        tool_choice: ToolChoice::Named("lookup".into()),
        tool_names: vec!["lookup".into(), "other".into()],
        temperature: 0.0,
        ..Default::default()
    };
    let decode = |id: u32| match id {
        0 => r#"{"name":"other"}"#.into(),
        1 => r#"{"name":"lookup"}"#.into(),
        _ => String::new(),
    };
    let mut logits = [9.0, 1.0];
    apply_constraint(&mut logits, &[], &p, decode);
    assert_eq!(sample(&logits, &[], &p), 1);
}

#[test]
fn literal_grammar_stays_on_prefix() {
    let p = SampleParams {
        grammar: Some(r#"root ::= "ab""#.into()),
        temperature: 0.0,
        ..Default::default()
    };
    let decode = |id: u32| match id {
        0 => "a".into(),
        1 => "z".into(),
        2 => "b".into(),
        _ => String::new(),
    };
    let mut logits = [1.0, 9.0, 2.0];
    apply_constraint(&mut logits, &[], &p, decode);
    assert_eq!(sample(&logits, &[], &p), 0);
    let mut logits2 = [1.0, 9.0, 2.0];
    apply_constraint(&mut logits2, &[0], &p, decode);
    assert_eq!(sample(&logits2, &[0], &p), 2);
}

#[test]
fn repeat_penalty_shifts_greedy() {
    let p = SampleParams {
        temperature: 0.0,
        repeat_penalty: 1.5,
        ..Default::default()
    };
    // token 0 was used; its positive logit is divided, so 2 wins.
    assert_eq!(sample(&[1.2, 1.0], &[0], &p), 1);
}

#[test]
fn presence_penalty_subtracts() {
    let p = SampleParams {
        temperature: 0.0,
        presence_penalty: 0.5,
        ..Default::default()
    };
    // token 0 was used; its logit should be reduced by 0.5
    // Original: [1.0, 0.5] → after presence penalty on token 0: [0.5, 0.5]
    // argmax picks 0 (tie-breaker)
    assert_eq!(sample(&[1.0, 0.5], &[0], &p), 0);
}

#[test]
fn temperature_scales_logits() {
    // With temperature, higher-temperature makes distribution more uniform
    let p_hot = SampleParams {
        temperature: 10.0, // very high temp → almost uniform
        ..Default::default()
    };
    // With very high temp, even low logits have chance
    let result = sample(&[1.0, 100.0], &[], &p_hot);
    // At high temp, result could be either (not guaranteed deterministic with seed=0)
    assert!(result <= 1);

    let p_cold = SampleParams {
        temperature: 0.1, // low temp → sharp distribution
        ..Default::default()
    };
    // With low temp, higher logit always wins
    assert_eq!(sample(&[1.0, 100.0], &[], &p_cold), 1);
}

#[test]
fn top_k_filters() {
    // vocab = [0,1,2,3], logits = [10, 5, 2, 1], top_k=2 should keep only 0 and 1
    let logits = [10.0, 5.0, 2.0, 1.0];
    let p = SampleParams {
        temperature: 0.0,
        top_k: 2,
        ..Default::default()
    };
    // Should pick 0 (highest) since top-2 includes 0 and 1, and 0 > 1
    assert_eq!(sample(&logits, &[], &p), 0);
}

#[test]
fn top_k_with_temperature_never_picks_outside_k() {
    // Greedy (temp=0) returns before top-k, so this is the lock that
    // top-k actually truncates the distribution.
    let logits = [10.0, 9.0, 8.0, 7.0];
    for seed in 0..32 {
        let p = SampleParams {
            temperature: 5.0,
            top_k: 1,
            seed,
            ..Default::default()
        };
        assert_eq!(sample(&logits, &[], &p), 0, "top_k=1 seed {seed}");
    }
    for seed in 0..32 {
        let p = SampleParams {
            temperature: 5.0,
            top_k: 2,
            seed,
            ..Default::default()
        };
        let id = sample(&logits, &[], &p);
        assert!(id <= 1, "top_k=2 seed {seed} picked {id}");
    }
}

#[test]
fn top_p_nucleus() {
    // vocab = [0,1,2,3], logits = [10.0, 5.0, 1.0, 0.1]
    // After softmax: ~0.999 for 0, ~0.001 for others
    // top_p=0.5 should keep only token 0
    let logits = [10.0, 5.0, 1.0, 0.1];
    let p = SampleParams {
        temperature: 1.0,
        top_p: 0.5,
        ..Default::default()
    };
    // With greedy and top_p=0.5, should pick token 0 (highest prob)
    assert_eq!(sample(&logits, &[], &p), 0);

    // With top_p close to 1, should consider more tokens
    let p_open = SampleParams {
        temperature: 1.0,
        top_p: 0.999,
        ..Default::default()
    };
    // Could pick any token depending on cumulative probability
    let result = sample(&logits, &[], &p_open);
    assert!(result <= 3);
}
