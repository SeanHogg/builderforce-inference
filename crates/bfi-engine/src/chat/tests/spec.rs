//! Speculative decoding on toy models: whatever the draft proposes, the output must be the
//! target's own, and a rejection must leave the target's KV exactly as a cold run does.

use bfi_runtime::openai::ChatRequest;
use bfi_runtime::Tokenizer;
use serde_json::{json, Value};

use super::*;
use crate::draft::DraftStatus;
use crate::errors::Kind;
use crate::loader::Loaded;
use crate::chat::speculative::{draft_len, Report, FOLLOWED, NO_DRAFT_MODEL, RECURRENT_STATE};

/// Token `i` is the piece `t{i}`.
fn tokenizer(n: usize) -> Tokenizer {
    Tokenizer::from_parts((0..n).map(|i| format!("t{i}")).collect(), vec![])
}

const GREEDY: &str = r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":24}"#;

struct Out {
    generated: Generated,
    turn: ChatTurn,
    target: Runner,
    chunks: Vec<String>,
}

/// One turn the way `chat` runs it, over a hand-made prompt: prefill, then `decode`.
fn generate(target_recurrent: bool, draft: Option<Runner>, draft_len: Option<usize>, request: &str) -> Out {
    let (mut target, _) = runner(target_recurrent);
    let ids = prompt(12, 1);
    let plan = ChatRequest::from_json(request).unwrap().plan(None).unwrap();
    let mut turn = ChatTurn::new(&plan, &ids, target.n_ctx(), "c".into(), 0).unwrap();
    let stop = || false;
    let mut cache = PrefixCache::new(0);
    let Prefilled { logits, .. } = block_on(begin(&mut target, &mut cache, &ids, &TestHost, &stop)).unwrap();
    let (tok, mut chunks, mut draft) = (tokenizer(V), Vec::new(), draft);
    let generated = {
        let mut emit = |c: &str| {
            chunks.push(c.to_string());
            Ok(())
        };
        let fut = decode(
            &mut target,
            draft.as_mut(),
            draft_len,
            &tok,
            &[],
            &mut turn,
            ids,
            logits,
            &TestHost,
            &mut emit,
            &stop,
        );
        block_on(fut).unwrap()
    };
    Out { generated, turn, target, chunks }
}

fn draft_runner(skew: Option<usize>) -> Runner {
    toy_runner(false, V, skew).0
}

fn plain(request: &str) -> Out {
    generate(false, None, None, request)
}

fn speculate(skew: Option<usize>, k: usize, request: &str) -> Out {
    generate(false, Some(draft_runner(skew)), Some(k), request)
}

fn kv_rows(runner: &Runner) -> (usize, Vec<f32>) {
    match runner {
        Runner::Cpu(s) => {
            let st = s.state();
            (st.n, st.host().unwrap().k[0].as_f32().unwrap()[..st.n].to_vec())
        }
        #[cfg(feature = "webgpu")]
        Runner::Gpu(_) => unreachable!("the toy models run on the CPU backend"),
    }
}

fn assert_same_output(a: &Out, b: &Out) {
    assert_eq!(a.turn.generated(), b.turn.generated(), "token-identical output");
    assert_eq!(a.turn.completion_json(), b.turn.completion_json());
    assert_eq!(a.generated.held, b.generated.held);
    assert_eq!(a.generated.logits, b.generated.logits);
}

#[test]
fn regression_speculative_greedy_output_equals_non_speculative_greedy_output() {
    let want = plain(GREEDY);
    assert_eq!(want.turn.generated().len(), 24);
    // Draft equal to the target, always wrong, wrong a third of the time: every draft
    // quality and several draft lengths give the same tokens.
    for skew in [None, Some(1), Some(3)] {
        for k in [1, 2, 4, 7] {
            let got = speculate(skew, k, GREEDY);
            assert_same_output(&want, &got);
            assert!(got.generated.speculative.is_some(), "skew {skew:?} k {k}");
        }
    }
}

#[test]
fn regression_speculative_sampling_with_a_single_token_support_equals_plain() {
    // top_k 1 makes the sampled path deterministic, but it still runs the rejection rule.
    let req = r#"{"messages":[{"role":"user","content":"hi"}],"temperature":1,"top_k":1,"max_tokens":24}"#;
    let want = plain(req);
    for skew in [None, Some(1), Some(3)] {
        assert_same_output(&want, &speculate(skew, 4, req));
    }
}

#[test]
fn regression_a_draft_equal_to_the_target_is_fully_accepted() {
    let out = speculate(None, 4, GREEDY);
    // 24 tokens in six rounds of four; every drafted token was the target's.
    assert_eq!(out.generated.speculative, Some(Report::Used { proposed: 24, accepted: 24 }));
}

#[test]
fn regression_an_always_wrong_draft_is_never_accepted_and_the_output_is_still_correct() {
    let out = speculate(Some(1), 4, GREEDY);
    let Some(Report::Used { proposed, accepted }) = out.generated.speculative else {
        panic!("speculation ran");
    };
    assert_eq!(accepted, 0);
    assert_eq!(proposed, 4 * 24, "one round per token, four proposed each");
    assert_same_output(&plain(GREEDY), &out);
}

#[test]
fn regression_a_partly_right_draft_accepts_some_and_proposes_more_than_it_accepts() {
    let out = speculate(Some(3), 4, GREEDY);
    let Some(Report::Used { proposed, accepted }) = out.generated.speculative else {
        panic!("speculation ran");
    };
    assert!(accepted > 0 && accepted < proposed, "{accepted} of {proposed}");
}

#[test]
fn regression_kv_state_after_a_rejection_matches_a_cold_run() {
    let cold = plain(GREEDY);
    for skew in [Some(1), Some(3)] {
        let spec = speculate(skew, 5, GREEDY);
        let (n, rows) = kv_rows(&spec.target);
        let (cold_n, cold_rows) = kv_rows(&cold.target);
        assert_eq!((n, &rows), (cold_n, &cold_rows), "skew {skew:?}: rolled-back rows were overwritten");
        assert_eq!(spec.target.n_past(), spec.generated.held.len());
        assert_eq!(spec.generated.logits, cold.generated.logits);
    }
}

#[test]
fn regression_streamed_chunks_are_the_same_with_and_without_speculation() {
    let req = r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":24,"stream":true}"#;
    let want = plain(req);
    assert!(!want.chunks.is_empty());
    assert_eq!(speculate(Some(3), 4, req).chunks, want.chunks);
}

#[test]
fn regression_a_recurrent_model_disables_speculation_and_says_so() {
    let want = generate(true, None, None, GREEDY);
    let got = generate(true, Some(draft_runner(None)), Some(4), GREEDY);
    assert_eq!(got.generated.speculative, Some(Report::Disabled(RECURRENT_STATE)));
    assert_same_output(&want, &got);
    let json: Value = serde_json::from_str(&got.generated.speculative.unwrap().apply(&got.turn.completion_json())).unwrap();
    assert_eq!(json["speculativeDisabled"], "recurrent_state");
    assert!(json.get("speculative").is_none());
    // A recurrent DRAFT cannot roll back either.
    let recurrent_draft = toy_runner(true, V, None).0;
    let got = generate(false, Some(recurrent_draft), Some(4), GREEDY);
    assert_eq!(got.generated.speculative, Some(Report::Disabled(RECURRENT_STATE)));
    assert_same_output(&plain(GREEDY), &got);
}

#[test]
fn regression_without_a_draft_model_the_request_runs_plain_and_reports_it() {
    let got = generate(false, None, Some(4), GREEDY);
    assert_eq!(got.generated.speculative, Some(Report::Disabled(NO_DRAFT_MODEL)));
    assert_same_output(&plain(GREEDY), &got);
    assert_eq!(plain(GREEDY).generated.speculative, None, "not asked for = not reported");
    // draftLen 0 is today's path even with a draft loaded.
    let zero = generate(false, Some(draft_runner(None)), None, GREEDY);
    assert_eq!(zero.generated.speculative, None);
}

#[test]
fn regression_the_result_json_carries_speculative_proposed_and_accepted() {
    let out = speculate(Some(3), 4, GREEDY);
    let report = out.generated.speculative.clone().unwrap();
    let json: Value = serde_json::from_str(&report.apply(&with_reuse(&out.turn.completion_json(), 0))).unwrap();
    let Report::Used { proposed, accepted } = report else { panic!("used") };
    assert_eq!(json["speculative"], json!({ "proposed": proposed, "accepted": accepted }));
    assert_eq!(json["reusedPrefixTokens"], 0, "the existing extras are kept");
}

#[test]
fn regression_a_draft_with_a_different_vocabulary_is_refused_and_decoding_stays_plain() {
    let target = || Loaded::new(runner(false).0, (tokenizer(V), None), PrefixCache::new(0));
    // A compatible draft is adopted.
    let mut loaded = target();
    loaded.attach_draft(Loaded::new(draft_runner(Some(3)), (tokenizer(V), None), PrefixCache::new(0)));
    assert!(loaded.draft.is_some());
    assert!(matches!(loaded.draft_status, Some(DraftStatus::Ready { arch: "toy", .. })));
    assert_eq!(loaded.info().draft, loaded.draft_status);

    // A smaller vocabulary: refused with the typed error.
    let mut loaded = target();
    let small = Loaded::new(toy_runner(false, V / 2, None).0, (tokenizer(V / 2), None), PrefixCache::new(0));
    loaded.attach_draft(small);
    assert!(loaded.draft.is_none(), "a mismatched draft is dropped");
    let Some(DraftStatus::Refused(e)) = &loaded.draft_status else { panic!("refused") };
    assert_eq!(e.kind, Kind::DraftMismatch);
    assert!(e.to_string().starts_with("draft_vocab_mismatch:"), "{e}");
    let info = loaded.info().to_json();
    assert_eq!(info["draftModel"]["loaded"], false);
    assert!(info["draftModel"]["refused"].as_str().unwrap().starts_with("draft_vocab_mismatch:"));

    // The same size with different pieces: also refused.
    let mut loaded = target();
    let renamed = Tokenizer::from_parts((0..V).map(|i| format!("u{i}")).collect(), vec![]);
    loaded.attach_draft(Loaded::new(draft_runner(None), (renamed, None), PrefixCache::new(0)));
    assert!(loaded.draft.is_none());
    assert!(matches!(loaded.draft_status, Some(DraftStatus::Refused(_))));

    // Then a request that asks for speculation runs non-speculatively.
    let got = generate(false, loaded.draft.as_mut().map(|d| std::mem::replace(&mut d.model, draft_runner(None))), Some(4), GREEDY);
    assert_eq!(got.generated.speculative, Some(Report::Disabled(NO_DRAFT_MODEL)));
    assert_same_output(&plain(GREEDY), &got);
}

#[test]
fn regression_a_turn_near_the_context_end_drafts_only_what_fits() {
    // 12-token prompt in a 128 context with no max_tokens: runs to the context end.
    let req = r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0}"#;
    let want = plain(req);
    let got = speculate(Some(3), 7, req);
    assert_same_output(&want, &got);
    assert!(got.generated.held.len() < CTX, "no draft past the context");
}

#[test]
fn regression_chat_request_speculative_field_parses_into_a_draft_length() {
    let parse = |req: &str| draft_len(ChatRequest::from_json(req).unwrap().speculative.as_ref());
    assert_eq!(parse(r#"{"messages":[],"speculative":{"draftLen":4}}"#), Some(4));
    assert_eq!(parse(r#"{"messages":[],"speculative":{"draftLen":0}}"#), None);
    assert_eq!(parse(r#"{"messages":[]}"#), None);
}

#[test]
fn regression_a_round_follows_the_target_without_rereading_the_sequence() {
    // regression: every round compared the whole sequence with the draft's and copied it,
    // so a reply of n tokens cost O(n²). A round now touches the few tokens since the last
    // one, whatever the reply's length and the draft's quality.
    let k = 4;
    for skew in [None, Some(1), Some(3)] {
        for tokens in [8, 32, 96] {
            let req = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"temperature":0,"max_tokens":{tokens}}}"#);
            let before = FOLLOWED.with(|c| c.get());
            let out = speculate(skew, k, &req);
            let followed = FOLLOWED.with(|c| c.get()) - before;
            assert_same_output(&plain(&req), &out);
            assert_eq!(out.turn.generated().len(), tokens);
            let Some(Report::Used { proposed, .. }) = out.generated.speculative else { panic!("speculation ran") };
            // The first round reads the 12-token prompt; a later one at most the last synced
            // token, the k accepted and the replacement, and copies at most two of them.
            let rounds = proposed / k;
            assert!(followed <= 2 * 12 + rounds * (k + 4), "skew {skew:?}, {tokens} tokens: {followed} in {rounds} rounds");
        }
    }
}
