//! A generation ends at an end token that is not the EOS, on the toy `Model` of
//! [`super::decode_tests`]: plain, by prompt lookup and with a draft model.

use super::decode_tests::{engine, greedy, run, PROMPT};
use super::draft_tests::with_draft;
use super::*;
use crate::tokenize::spm_tests::spm_of;
use bfi_gguf::MetaValue;
use std::ops::ControlFlow;

/// The toy's id that is an end token here.
const END: u32 = 0;

/// The toy's vocabulary with `<|end|>`, a control token, as [`END`], and no EOS in it.
fn ending(mut e: Engine) -> Engine {
    let vocab = [("<|end|>", 0.0, 3), ("b", 0.0, 1), ("c", 0.0, 1), ("d", 0.0, 1), ("e", 0.0, 1), ("f", 0.0, 1)];
    let extra = vec![
        ("tokenizer.ggml.eos_token_id", MetaValue::U32(99)),
        ("tokenizer.ggml.add_bos_token", MetaValue::Bool(false)),
        ("tokenizer.ggml.add_space_prefix", MetaValue::Bool(false)),
    ];
    e.tokenizer = spm_of(&vocab, extra);
    e
}

#[test]
fn regression_every_decode_loop_stops_before_an_end_token_that_is_not_the_eos() {
    let endless = run(&mut engine(false, None), &PROMPT, &greedy(40));
    let at = endless.iter().position(|&t| t == END).expect("the toy says it");
    assert!(at > 0);
    for e in [engine(false, None), engine(false, Some(SpecLookup::default())), with_draft(false, 3, 4)] {
        assert_eq!(run(&mut ending(e), &PROMPT, &greedy(40)), endless[..at]);
    }
}

#[test]
fn regression_a_stream_does_not_report_an_end_token_that_comes_first() {
    let mut e = ending(engine(false, None));
    let mut reported = 0;
    // The toy answers a history of five that ends in `e` with END.
    let text = e.generate_text_events_marked("bcdee", greedy(8), || reported += 1, |_| ControlFlow::Continue(())).unwrap();
    assert_eq!((text.as_str(), reported, e.last_generated_tokens()), ("", 0, 0));
}
