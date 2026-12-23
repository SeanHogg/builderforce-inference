//! Reporting a generation as it runs (token / text streams and events), and stopping it
//! from the callback: on the toy `Model` of [`super::decode_tests`], plain and with a
//! draft model.

use super::decode_tests::{engine, greedy};
use super::draft_tests::with_draft;
use super::*;
use std::ops::ControlFlow;

const PROMPT_TEXT: &str = "bcdebcdeb";

/// The plain engine and the one with a draft model, fresh.
const MAKERS: [fn() -> Engine; 2] = [|| engine(false, None), || with_draft(false, 3, 4)];

/// The tokens of [`PROMPT_TEXT`].
fn prompt_ids(e: &Engine) -> Vec<u32> {
    e.tokenizer().encode(PROMPT_TEXT, true).unwrap()
}

/// A text stream of [`PROMPT_TEXT`] on `e` that says `Break` at its third piece: the text
/// and the pieces it was given.
fn stopped_at_the_third_piece(e: &mut Engine) -> (String, usize) {
    let mut pieces = 0;
    let text = e
        .generate_text_stream(PROMPT_TEXT, greedy(100), |_| {
            pieces += 1;
            if pieces == 3 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
        })
        .unwrap();
    (text, pieces)
}

/// The next request on `e` is answered as a fresh `make()` engine answers it, with its
/// prompt reused from the cache: `forwarded` tokens go through the model for it.
fn assert_the_next_request_reuses_the_prompt(e: &mut Engine, make: fn() -> Engine, forwarded: u64) {
    let before = e.forwarded_tokens();
    let again = e.generate(PROMPT_TEXT, greedy(12)).unwrap();
    assert_eq!(e.forwarded_tokens() - before, forwarded, "the cached prompt was reused, not prefilled again");
    assert_eq!(again, make().generate(PROMPT_TEXT, greedy(12)).unwrap());
}

#[test]
fn a_stream_that_says_break_stops_the_generation_and_still_caches_it() {
    for make in MAKERS {
        let mut e = make();
        let (text, pieces) = stopped_at_the_third_piece(&mut e);
        assert_eq!(pieces, 3, "no piece after the break");
        assert!(e.last_generated_tokens() < 100, "stopped early: {}", e.last_generated_tokens());
        assert!(text.len() >= 2, "{text:?}");
        let ids = prompt_ids(&e);
        assert!(e.prefix_cache.lookup(&ids).is_some(), "the stopped sequence is cached like a finished one");
        assert_eq!(e.last_prompt_tokens(), ids.len());
    }
}

#[test]
fn regression_a_stopped_generation_leaves_the_engine_as_a_finished_one_would() {
    for make in MAKERS {
        let mut e = make();
        let _ = stopped_at_the_third_piece(&mut e);
        // The cached entry is the longer stopped sequence, rewound to the prompt with one
        // token forwarded for its logits (as `completion_is_cached_and_resumes_the_next_prompt`).
        assert_the_next_request_reuses_the_prompt(&mut e, make, 1);
    }
}

#[test]
fn text_events_report_the_prompt_length_before_any_text() {
    let mut e = engine(false, None);
    let ids = prompt_ids(&e);
    let mut seen = Vec::new();
    let out = e
        .generate_text_events(PROMPT_TEXT, greedy(20), |ev| {
            seen.push(match ev {
                TextEvent::Prompt(n) => format!("prompt {n}"),
                TextEvent::Text(s) => s.to_string(),
            });
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(seen[0], format!("prompt {}", ids.len()));
    assert_eq!(seen[1..].concat(), out);
    assert_eq!(out, engine(false, None).generate(PROMPT_TEXT, greedy(20)).unwrap());
}

/// `generate` (on a fresh `make()` engine) breaks on the prompt event. It must decode
/// nothing and leave the processed prompt cached whole, with its logits: the next request
/// forwards nothing and is answered as a fresh engine answers it.
fn assert_a_break_on_the_prompt_decodes_nothing(make: fn() -> Engine, generate: impl Fn(&mut Engine) -> String) {
    let mut e = make();
    assert_eq!(generate(&mut e), "");
    assert_eq!(e.last_generated_tokens(), 0);
    assert!(e.prefix_cache.lookup(&prompt_ids(&e)).is_some(), "the processed prompt is still cached");
    assert_the_next_request_reuses_the_prompt(&mut e, make, 0);
}

#[test]
fn regression_a_break_on_the_prompt_event_decodes_nothing() {
    for make in MAKERS {
        assert_a_break_on_the_prompt_decodes_nothing(make, |e| {
            e.generate_text_events(PROMPT_TEXT, greedy(20), |ev| match ev {
                TextEvent::Prompt(_) => ControlFlow::Break(()),
                TextEvent::Text(_) => panic!("no text after a break on the prompt"),
            })
            .unwrap()
        });
    }
}

#[test]
fn regression_token_events_report_the_prompt_and_a_break_there_decodes_nothing() {
    for make in MAKERS {
        let mut e = make();
        let ids = prompt_ids(&e);
        let mut seen = Vec::new();
        let out = e
            .generate_events(PROMPT_TEXT, greedy(20), |ev| {
                seen.push(ev);
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(seen[0], TokenEvent::Prompt(ids.len()));
        let tokens: Vec<u32> = seen[1..].iter().map(|ev| match ev {
            TokenEvent::Token(t) => *t,
            TokenEvent::Prompt(_) => panic!("one prompt event, first"),
        }).collect();
        assert_eq!(e.tokenizer().decode(&tokens).unwrap(), out);

        assert_a_break_on_the_prompt_decodes_nothing(make, |e| {
            e.generate_events(PROMPT_TEXT, greedy(20), |ev| match ev {
                TokenEvent::Prompt(_) => ControlFlow::Break(()),
                TokenEvent::Token(_) => panic!("no token after a break on the prompt"),
            })
            .unwrap()
        });
    }
}

#[test]
fn regression_a_greedy_trace_matches_greedy_generation() {
    let mut e = engine(false, None);
    let trace = e.generate_greedy_trace(PROMPT_TEXT, 16).unwrap();
    let mut plain = engine(false, None);
    assert_eq!(trace.text, plain.generate(PROMPT_TEXT, greedy(16)).unwrap());
    assert_eq!(trace.token_ids.len(), plain.last_generated_tokens());
    assert_eq!(trace.last_logits.len(), e.n_vocab());
    assert_eq!(e.last_prompt_tokens(), prompt_ids(&e).len(), "the trace records its prompt");
    assert_eq!(e.last_generated_tokens(), trace.token_ids.len());
}

#[test]
fn a_break_on_the_first_token_generates_nothing_more() {
    let mut e = engine(false, None);
    let mut calls = 0;
    let out = e
        .generate_stream(PROMPT_TEXT, greedy(50), |_| {
            calls += 1;
            ControlFlow::Break(())
        })
        .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(out, "", "the first token was reported but never appended");
    assert_eq!(e.last_generated_tokens(), 0);
}
