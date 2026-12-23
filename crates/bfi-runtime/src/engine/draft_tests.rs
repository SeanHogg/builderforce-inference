//! Draft-model speculative decoding on the toy `Model` of [`super::decode_tests`]: greedy
//! output must equal plain greedy decode token for token, rejected drafts must be rolled
//! back on both models, and a draft with another vocabulary must be refused.

use super::decode_tests::{engine, greedy, run, toy_tokenizer, Toy, CTX, PROMPT, V};
use super::draft::DraftModel;
use super::*;

/// A draft toy that agrees with the KV target except every `noise`-th position.
fn draft(noise: usize, k: usize) -> DraftModel {
    DraftModel::new(Box::new(Toy { recurrent: false, noise }), &toy_tokenizer(), k, &toy_tokenizer(), V).unwrap()
}

fn with_draft(recurrent: bool, noise: usize, k: usize) -> Engine {
    let mut e = engine(recurrent, None);
    e.draft = Some(draft(noise, k));
    e
}

#[test]
fn draft_greedy_is_token_identical_to_plain_decode() {
    let params = greedy(60);
    let plain = run(&mut engine(false, None), &PROMPT, &params);
    for (noise, k) in [(0, 4), (3, 4), (2, 3), (7, 8), (5, 1)] {
        let mut e = with_draft(false, noise, k);
        let fast = run(&mut e, &PROMPT, &params);
        assert_eq!(fast, plain, "noise {noise}, k {k}: speculative greedy must equal plain greedy");
        let st = e.spec_stats();
        assert!(st.verify_passes > 0 && st.accepted > 0, "noise {noise}: {st:?}");
        if noise == 0 {
            assert_eq!(st.accepted, st.drafted, "a perfect draft is always accepted: {st:?}");
            assert!(st.verify_passes * 2 < 60, "k tokens per pass: {st:?}");
        } else {
            assert!(st.accepted < st.drafted, "noise {noise}: some drafts must be rejected: {st:?}");
        }
    }
}

#[test]
fn draft_rejections_roll_back_a_recurrent_target() {
    // The recurrent target also depends on a running sum the KV draft does not model, so
    // its drafts are rejected often; the snapshot restore must keep the output exact.
    let params = greedy(50);
    let plain = run(&mut engine(true, None), &PROMPT, &params);
    let mut e = with_draft(true, 0, 4);
    assert_eq!(run(&mut e, &PROMPT, &params), plain);
    let st = e.spec_stats();
    assert!(st.accepted > 0 && st.accepted < st.drafted, "{st:?}");
}

#[test]
fn draft_respects_max_tokens_and_context() {
    for max in [1u32, 2, 3, 5, 9] {
        let mut e = with_draft(false, 3, 8);
        assert_eq!(run(&mut e, &PROMPT, &greedy(max)).len(), max as usize);
    }
    let mut e = with_draft(false, 3, 4);
    let n = CTX - PROMPT.len() - 1;
    assert_eq!(run(&mut e, &PROMPT, &greedy(n as u32)).len(), n, "decoding to the context limit never overflows either KV");
}

#[test]
fn draft_sampling_runs_to_length() {
    let params = SampleParams { max_tokens: 40, temperature: 0.8, seed: 11, ..SampleParams::default() };
    let mut e = with_draft(false, 3, 4);
    let out = run(&mut e, &PROMPT, &params);
    assert_eq!(out.len(), 40);
    assert!(out.iter().all(|&t| (t as usize) < V));
}

#[test]
fn draft_len_zero_decodes_without_the_draft() {
    let params = greedy(20);
    let mut e = with_draft(false, 0, 4);
    e.set_draft_len(0).unwrap();
    let out = run(&mut e, &PROMPT, &params);
    assert_eq!(out, run(&mut engine(false, None), &PROMPT, &params));
    assert_eq!(e.spec_stats(), SpecStats::default(), "no verify pass ran");
    assert!(engine(false, None).set_draft_len(4).is_err(), "no draft model loaded");
    assert!(engine(false, None).set_draft_len(0).is_ok());
}

#[test]
fn draft_resyncs_by_rewinding_to_the_shared_prefix() {
    let mut d = draft(0, 4);
    let a = [1, 2, 3, 4, 1, 2];
    let first = d.propose(&a, 3).unwrap();
    assert_eq!(d.held().len(), a.len() + 2, "holds ctx + all but the last proposal");

    // A context that diverges after 4 tokens: the draft rewinds and proposes exactly what a
    // fresh draft would.
    let b = [1, 2, 3, 4, 5, 0, 1];
    let resynced = d.propose(&b, 3).unwrap();
    assert_eq!(resynced, draft(0, 4).propose(&b, 3).unwrap());
    assert_eq!(&d.held()[..b.len()], &b);

    // A strict prefix of what is held: rewinds one past it to recompute its logits.
    let again = d.propose(&a[..4], 3).unwrap();
    assert_eq!(again, draft(0, 4).propose(&a[..4], 3).unwrap());
    assert_ne!(first, Vec::<u32>::new());
}

#[test]
fn draft_with_another_vocabulary_is_refused() {
    let other = Tokenizer::from_parts(["a", "b", "c", "d", "e", "z"].into_iter().map(String::from).collect(), Vec::new());
    let toy = || -> Box<dyn bfi_models::Model> { Box::new(Toy { recurrent: false, noise: 0 }) };
    let err = DraftModel::new(toy(), &other, 4, &toy_tokenizer(), V).err().expect("pieces differ");
    assert!(err.to_string().contains("vocabulary mismatch"), "{err}");
    let err = DraftModel::new(toy(), &toy_tokenizer(), 4, &toy_tokenizer(), V + 1).err().expect("sizes differ");
    assert!(err.to_string().contains("vocabulary mismatch"), "{err}");
}

#[test]
fn recurrent_draft_is_refused() {
    let toy = Box::new(Toy { recurrent: true, noise: 0 });
    let err = DraftModel::new(toy, &toy_tokenizer(), 4, &toy_tokenizer(), V).err().expect("recurrent draft");
    assert!(err.to_string().contains("recurrent"), "{err}");
}

#[test]
fn first_token_is_reported_before_the_rest_and_output_is_unchanged() {
    // `generate_with_first` picks the first token early; the output must not change.
    let params = greedy(12);
    let plain = run(&mut engine(false, None), &PROMPT, &params);
    let mut e = with_draft(false, 3, 4);
    let mut slot = e.prefill_ids(PROMPT.to_vec(), &params, false).unwrap();
    let first = e.pick(&slot.logits.values, &slot, &params);
    slot.pending = Some(first);
    while !slot.done {
        e.step(&mut slot, &params).unwrap();
    }
    let out = e.finish(slot);
    assert_eq!(out, plain);
    assert_eq!(first, plain[0]);
}

#[test]
fn spec_lookup_and_draft_model_are_exclusive_at_load() {
    let opts = EngineOptions {
        spec_lookup: Some(SpecLookup::default()),
        spec_draft: Some(SpecDraft { path: "missing.gguf".into(), draft_len: 4 }),
        ..EngineOptions::default()
    };
    let err = Engine::load_with("missing.gguf", opts).err().expect("both modes");
    assert!(err.to_string().contains("choose one"), "{err}");
}
