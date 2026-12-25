//! Whole generations on the toy `Model` of [`super::decode_tests`]: what a seed gives, and
//! where an answer ends.

use std::collections::HashSet;

use super::decode_tests::{engine, greedy, run, CTX, PROMPT};
use super::*;

/// So hot that the toy's six tokens are all about as likely.
fn hot(seed: u64) -> SampleParams {
    SampleParams { max_tokens: 40, temperature: 1_000.0, seed, ..SampleParams::default() }
}

fn modes() -> [Option<SpecLookup>; 2] {
    [None, Some(SpecLookup::default())]
}

#[test]
fn regression_a_request_draws_from_one_generator_that_moves_on_with_each_token() {
    // regression: every token took the first draw of the same seed, so a flat distribution
    // gave the same token for the whole answer.
    for spec in modes() {
        let text = |seed| run(&mut engine(false, spec), &PROMPT, &hot(seed));
        let first = text(1);
        assert!(first.iter().collect::<HashSet<_>>().len() >= 4, "{first:?}");
        assert_eq!(text(1), first, "the same seed, the same text");
        assert_ne!(text(2), first, "another seed, another text");
    }
}

#[test]
fn regression_two_sequences_of_a_batch_do_not_share_their_draws() {
    let texts = engine(false, None).generate_batch(&["bcde", "bcde"], hot(1)).unwrap();
    assert_ne!(texts[0], texts[1]);
    assert_eq!(engine(false, None).generate_batch(&["bcde", "bcde"], hot(1)).unwrap(), texts);
}

#[test]
fn greedy_output_does_not_depend_on_the_seed() {
    for spec in modes() {
        let text = |seed| run(&mut engine(false, spec), &PROMPT, &SampleParams { seed, ..greedy(40) });
        assert_eq!(text(0), text(99));
    }
}

#[test]
fn regression_a_max_tokens_past_the_context_ends_at_it() {
    // regression: the decode went on until the model refused a token ("KV overflow").
    let room = CTX - "bcde".len();
    for recurrent in [false, true] {
        for spec in modes() {
            for (max_tokens, made) in [(1_000, room), (room as u32 + 1, room), (room as u32, room), (0, room), (5, 5)] {
                let mut e = engine(recurrent, spec);
                assert_eq!(e.generate("bcde", greedy(max_tokens)).unwrap().len(), made, "max_tokens {max_tokens}");
                assert_eq!((e.last_generated_tokens(), e.last_finish()), (made, Finish::Length));
            }
        }
    }
    let mut e = engine(false, None);
    assert_eq!(e.generate_batch(&["bcde", "bc"], greedy(1_000)).unwrap()[1].len(), CTX - 2);
}

#[test]
fn an_answer_its_reader_cuts_short_did_not_run_out_of_length() {
    let mut e = engine(false, None);
    e.generate("bcde", greedy(3)).unwrap();
    let mut left = 2;
    let cut = e.generate_stream("bcde", greedy(100), |_| {
        left -= 1;
        if left == 0 { std::ops::ControlFlow::Break(()) } else { std::ops::ControlFlow::Continue(()) }
    });
    assert_eq!(cut.unwrap().len(), 2);
    assert_eq!(e.last_finish(), Finish::Stop, "and not the last answer's reason");
}

#[test]
fn regression_a_constrained_answer_stops_where_it_is_complete() {
    // regression: "bcd" and then token 0 up to `max_tokens`, with `Length`.
    let literal = |max_tokens| SampleParams { grammar: Some(r#"root ::= "bcd""#.into()), ..greedy(max_tokens) };
    for recurrent in [false, true] {
        for spec in modes() {
            let mut e = engine(recurrent, spec);
            for (max_tokens, says, finish) in [(12, "bcd", Finish::Stop), (3, "bcd", Finish::Stop), (2, "bc", Finish::Length)] {
                assert_eq!(e.generate("bcdebcde", literal(max_tokens)).unwrap(), says);
                assert_eq!((e.last_generated_tokens(), e.last_finish()), (says.len(), finish), "max_tokens {max_tokens}");
            }
            assert_eq!(e.generate_batch(&["bcde", "e"], literal(12)).unwrap(), ["bcd", "bcd"]);
            let nothing = SampleParams { grammar: Some(r#"root ::= """#.into()), ..greedy(12) };
            assert_eq!(e.generate("bcde", nothing).unwrap(), "");
            assert_eq!(e.last_finish(), Finish::Stop);
        }
    }
}

#[test]
fn regression_a_constraint_no_token_satisfies_is_an_error_and_keeps_the_prompt() {
    // regression: the answer was token 0 over and over.
    for grammar in [r#"root ::= "x""#, r#"root ::= "bx""#, "root ::= id(99)"] {
        for spec in modes() {
            let params = SampleParams { grammar: Some(grammar.into()), ..greedy(12) };
            let mut e = engine(false, spec);
            let err = e.generate("bcde", params.clone()).unwrap_err();
            assert!(matches!(err.downcast_ref(), Some(PromptError::Unsatisfiable)), "{grammar}: {err}");
            assert!(!e.prefix_cache.is_empty(), "a retry does not pay the prompt again");
            assert!(e.generate_batch(&["bcde"], params).is_err());
        }
    }
}
