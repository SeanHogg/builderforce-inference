//! Draft-model speculative decoding on the toy `Model` of [`super::decode_tests`]: greedy
//! output must equal plain greedy decode token for token, rejected drafts must be rolled
//! back on both models, and a draft with another vocabulary must be refused.

use super::decode_tests::{engine, greedy, run, toy_tokenizer, Toy, CTX, PROMPT, V};
use super::draft::{DraftModel, DraftTarget};
use super::*;
use std::ops::ControlFlow;

/// A draft for the toy target, whose context is `n_ctx` and logits per row `n_vocab`.
fn make(model: Box<dyn bfi_models::Model>, tok: &Tokenizer, k: usize, n_vocab: usize, n_ctx: usize) -> Result<DraftModel> {
    let target = toy_tokenizer();
    DraftModel::new(model, tok, k, DraftTarget { tokenizer: &target, n_vocab, n_ctx })
}

/// A draft toy that agrees with the KV target except every `noise`-th position.
fn draft(noise: usize, k: usize) -> DraftModel {
    make(Box::new(Toy { recurrent: false, noise }), &toy_tokenizer(), k, V, CTX).unwrap()
}

pub(super) fn with_draft(recurrent: bool, noise: usize, k: usize) -> Engine {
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
fn verify_passes_record_where_their_time_goes() {
    let mut e = with_draft(true, 3, 4);
    let _ = run(&mut e, &PROMPT, &greedy(40));
    let st = e.spec_stats();
    assert!(st.verify_passes > 0);
    assert!(st.propose_ns > 0 && st.verify_ns > 0, "the draft steps and the target pass are timed: {st:?}");
    e.reset_spec_stats();
    assert_eq!(e.spec_stats(), SpecStats::default());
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
    let err = make(toy(), &other, 4, V, CTX).err().expect("pieces differ");
    assert!(err.to_string().contains("vocabulary mismatch"), "{err}");
    let err = make(toy(), &toy_tokenizer(), 4, V + 1, CTX).err().expect("sizes differ");
    assert!(err.to_string().contains("vocabulary mismatch"), "{err}");
}

#[test]
fn recurrent_draft_is_refused() {
    let toy = Box::new(Toy { recurrent: true, noise: 0 });
    let err = make(toy, &toy_tokenizer(), 4, V, CTX).err().expect("recurrent draft");
    assert!(err.to_string().contains("recurrent"), "{err}");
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

#[test]
fn spec_lookup_cannot_be_turned_on_beside_a_draft_model() {
    let mut e = with_draft(false, 0, 4);
    let err = e.set_spec_lookup(Some(SpecLookup::default())).expect_err("draft loaded");
    assert!(err.to_string().contains("choose one"), "{err}");
    assert!(e.options().spec_lookup.is_none(), "nothing changed");
    e.set_spec_lookup(None).unwrap();
    engine(false, None).set_spec_lookup(Some(SpecLookup::default())).unwrap();
}

#[test]
fn regression_draft_kv_is_capped_at_the_target_context() {
    let d = make(Box::new(Toy { recurrent: false, noise: 0 }), &toy_tokenizer(), 4, V, 40).unwrap();
    assert_eq!(d.n_ctx(), 40, "the draft serves no more than the target holds");
    assert_eq!(d.kv_rows(), 40, "its KV cache is allocated for that context, not its own");
    assert_eq!(draft(0, 4).kv_rows(), CTX, "a target with a larger context keeps the draft's own");
}

#[test]
fn regression_a_capped_draft_still_decodes_to_the_context_limit() {
    let mut e = engine(false, None);
    e.draft = Some(make(Box::new(Toy { recurrent: false, noise: 3 }), &toy_tokenizer(), 4, V, 40).unwrap());
    let params = greedy(60);
    assert_eq!(run(&mut e, &PROMPT, &params), run(&mut engine(false, None), &PROMPT, &params));
}

#[test]
fn regression_batch_decode_does_not_share_the_one_draft_sequence() {
    let prompts = ["bcdebcdeb", "cdebc", "ebcd"];
    let params = greedy(20);
    let plain = engine(false, None).generate_batch(&prompts, params.clone()).unwrap();
    let mut e = with_draft(false, 0, 4);
    assert_eq!(e.generate_batch(&prompts, params).unwrap(), plain);
    assert_eq!(e.spec_stats(), SpecStats::default(), "the draft is not used by a batch");
    assert!(e.draft.as_ref().unwrap().held().is_empty(), "nor resynced between its sequences");
}

#[test]
fn generate_with_first_reports_the_first_token_once_and_keeps_the_output() {
    let params = greedy(12);
    let plain = engine(false, None).generate("bcdebcdeb", params.clone()).unwrap();
    for mut e in [engine(false, None), with_draft(false, 3, 4)] {
        let mut firsts = Vec::new();
        let out = e.generate_with_first("bcdebcdeb", params.clone(), |t| firsts.push(t)).unwrap();
        assert_eq!(out, plain, "reporting the first token early must not change the output");
        assert_eq!(firsts.len(), 1, "called once");
        assert!(out.starts_with(&e.tokenizer().decode(&firsts).unwrap()), "{firsts:?} is the first token of {out:?}");
    }
}

#[test]
fn generate_with_first_is_not_called_when_nothing_is_generated() {
    // `max_tokens: 0` decodes to the context; a prompt that fills it leaves no room at all,
    // which is an error, as it is for a `ChatTurn`.
    let mut e = engine(false, None);
    let mut called = false;
    let err = e.generate_with_first(&"b".repeat(CTX), greedy(0), |_| called = true).unwrap_err();
    assert!(err.to_string().starts_with("context_exceeded:"), "{err}");
    assert!(!called);
}

#[test]
fn generate_stream_reports_every_token_in_order() {
    let params = greedy(30);
    for mut e in [engine(false, None), with_draft(false, 3, 4), engine(false, Some(SpecLookup::default()))] {
        let mut ids = Vec::new();
        let out = e.generate_stream("bcdebcdeb", params.clone(), |t| {
            ids.push(t);
            ControlFlow::Continue(())
        })
        .unwrap();
        assert_eq!(ids.len(), 30);
        assert_eq!(e.tokenizer().decode(&ids).unwrap(), out);
        let mut pieces = Vec::new();
        let text = e
            .generate_text_stream("bcdebcdeb", params.clone(), |s| {
                pieces.push(s.to_string());
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(pieces.concat(), text, "the pieces concatenate to the completion");
        assert_eq!(text, out);
        assert!(pieces.len() > 1, "text arrives as it is generated, not at the end");
    }
}

/// The KV toy behind a context twice what it can hold: its forward fails mid-decode.
struct Overstated(Toy);

#[rustfmt::skip]
impl bfi_models::Model for Overstated {
    fn n_ctx(&self) -> usize { 2 * CTX }
    fn architecture(&self) -> &'static str { self.0.architecture() }
    fn n_layer(&self) -> usize { self.0.n_layer() }
    fn n_embd(&self) -> usize { self.0.n_embd() }
    fn n_vocab(&self) -> usize { self.0.n_vocab() }
    fn n_head(&self) -> usize { self.0.n_head() }
    fn n_head_kv(&self) -> usize { self.0.n_head_kv() }
    fn head_dim(&self) -> usize { self.0.head_dim() }
    fn state_layout(&self) -> bfi_models::StateLayout { self.0.state_layout() }
    // Not `n_ctx` tokens long: what it states is more than it holds.
    fn new_state(&self, _n_ctx: usize) -> Result<bfi_models::SeqState> { self.0.new_state(CTX) }
    fn forward(&self, tokens: &[u32], pos: &[i32], state: &mut bfi_models::SeqState) -> Result<bfi_models::Logits> {
        self.0.forward(tokens, pos, state)
    }
}

#[test]
fn regression_a_failed_generation_still_caches_its_prompt() {
    // The toy refuses to forward past its context, which a request cannot ask for; a model
    // that states a larger one fails mid-decode. The prompt state must still be cached for
    // the retry.
    let mut e = with_draft(false, 3, 4);
    e.model = Box::new(Overstated(Toy { recurrent: false, noise: 0 }));
    let ids = e.tokenizer().encode("bcdebcdeb", true).unwrap();
    assert!(e.generate("bcdebcdeb", greedy(10 * CTX as u32)).is_err());
    let hit = e.prefix_cache.lookup(&ids).expect("prompt cached on the error path");
    assert_eq!(hit.matched, ids.len());
    let before = e.forwarded_tokens();
    let retry = e.generate("bcdebcdeb", greedy(8)).unwrap();
    assert_eq!(e.forwarded_tokens() - before, 0, "the retry does not forward its prompt again");
    assert_eq!(retry, engine(false, None).generate("bcdebcdeb", greedy(8)).unwrap());
}

#[test]
fn regression_a_proposal_that_drafts_nothing_is_still_counted() {
    // One token: once it is pushed the budget leaves no room to draft (k = 0), so the
    // step proposes nothing and no verify pass follows. That proposal still counts (and
    // its time, too small to observe here, is in `propose_ns`).
    let mut e = with_draft(false, 3, 4);
    assert_eq!(run(&mut e, &PROMPT, &greedy(1)).len(), 1);
    let st = e.spec_stats();
    assert_eq!((st.proposals, st.verify_passes, st.drafted), (1, 0, 0), "{st:?}");

    // Over a longer run, proposals include the passes' and the empty ones.
    let mut e = with_draft(false, 3, 4);
    let _ = run(&mut e, &PROMPT, &greedy(40));
    let st = e.spec_stats();
    assert!(st.proposals >= st.verify_passes && st.verify_passes > 0, "{st:?}");
    assert!(st.propose_ns > 0, "the proposals' time is summed with their count: {st:?}");

    // The count and the time are noted together, never one without the other.
    let mut s = SpecStats::default();
    s.note_proposal(std::time::Duration::from_nanos(7));
    s.note_proposal(std::time::Duration::ZERO);
    assert_eq!((s.proposals, s.propose_ns), (2, 7), "{s:?}");
}
