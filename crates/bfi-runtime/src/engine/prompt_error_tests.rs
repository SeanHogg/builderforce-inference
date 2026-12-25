//! Prompts the engine refuses, by type, and the last length it accepts: on the toy
//! `Model` of [`super::decode_tests`].

use super::decode_tests::{engine, greedy, CTX};
use crate::{PromptError, Tokenizer};

/// A prompt of `n` one-letter tokens.
fn prompt(n: usize) -> String {
    "bcde".chars().cycle().take(n).collect()
}

fn over_context(e: &anyhow::Error) -> Option<(usize, usize)> {
    match e.downcast_ref::<PromptError>()? {
        PromptError::OverContext { tokens, n_ctx } => Some((*tokens, *n_ctx)),
        PromptError::Tokenize(_) => None,
    }
}

#[test]
fn regression_a_prompt_over_the_context_is_refused_by_type_and_one_that_fills_it_runs() {
    for recurrent in [false, true] {
        let mut e = engine(recurrent, None);
        // `max_tokens` 0 generates to the end of the context.
        assert_eq!(e.generate(&prompt(CTX - 1), greedy(0)).unwrap().len(), 1);
        assert_eq!(e.generate(&prompt(CTX), greedy(0)).unwrap(), "");
        assert_eq!(e.last_prompt_tokens(), CTX);

        let before = e.forwarded_tokens();
        let err = e.generate(&prompt(CTX + 1), greedy(0)).unwrap_err();
        assert_eq!(over_context(&err), Some((CTX + 1, CTX)));
        assert_eq!(err.to_string(), format!("context_exceeded: prompt is {} tokens; the loaded context is {CTX}", CTX + 1));
        assert_eq!(e.forwarded_tokens(), before, "refused before any forward");
        let err = e.generate_batch(&[&prompt(CTX + 1)], greedy(1)).unwrap_err();
        assert_eq!(over_context(&err), Some((CTX + 1, CTX)));
    }
}

#[test]
fn regression_a_hole_in_the_vocabulary_is_an_error_that_does_not_quote_the_prompt() {
    // regression: the message had the merged text, up to a whole word of the prompt. A byte
    // without a token is the prompt's fault, a merge without one the model file's.
    let mut e = engine(false, None);
    let strings = |s: &[&str]| s.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    e.tokenizer = Tokenizer::from_parts(strings(&["a", "b"]), strings(&["a b"]));
    for (text, says, prompts_fault) in [("ab", "no vocab entry for the result of a merge", false), ("a?", "no vocab entry for byte 0x3F", true)] {
        let err = e.generate(text, greedy(1)).unwrap_err();
        assert_eq!(matches!(err.downcast_ref(), Some(PromptError::Tokenize(_))), prompts_fault, "{text}: {err}");
        assert_eq!(err.to_string(), says);
    }
}

#[test]
fn regression_a_text_without_ids_is_refused_by_type() {
    let mut e = engine(false, None);
    let tokenize = |err: anyhow::Error| matches!(err.downcast_ref(), Some(PromptError::Tokenize(_)));
    assert!(tokenize(e.generate("b?", greedy(1)).unwrap_err()));
    assert!(tokenize(e.embed_counted("b?").unwrap_err()));
}
