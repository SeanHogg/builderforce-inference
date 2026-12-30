//! Tests of [`super`].

use super::super::{pools_picked, DECODE_MAX_TOKENS};
use super::*;

#[test]
fn a_region_of_a_step_uses_the_steps_pool_whatever_its_own_rows() {
    let prompt = DECODE_MAX_TOKENS + 1;
    assert!(Pool::for_tokens(1).is_team());
    in_step(prompt, || {
        assert!(!Pool::for_tokens(1).is_team(), "one row of a prompt");
        in_step(2, || assert!(Pool::for_tokens(1).is_team(), "the inner step's"));
        assert!(!Pool::for_tokens(1).is_team(), "the outer step again");
    });
    in_step(2, || assert!(!Pool::for_tokens(prompt).is_team(), "never fewer than its own rows"));
    assert!(Pool::for_tokens(1).is_team(), "no step left behind");
}

#[test]
fn a_step_that_panics_does_not_leave_its_pool_behind() {
    let step = std::panic::catch_unwind(|| in_step::<()>(DECODE_MAX_TOKENS + 1, || panic!("a request failed")));
    assert!(step.is_err());
    assert!(Pool::for_tokens(1).is_team());
}

#[test]
fn every_row_is_visited_once_by_one_thread_or_many() {
    for (n_rows, row_len) in [(0, 8), (3, 8), (5, 1 << 14), (40, 1 << 10)] {
        let run = || {
            let mut rows: Vec<usize> = (0..n_rows).collect();
            for_each_row_step(&mut rows, row_len, |row| *row = *row * 10 + 1);
            rows
        };
        let want: Vec<usize> = (0..n_rows).map(|i| i * 10 + 1).collect();
        assert_eq!(run(), want);
        assert_eq!(super::super::with_sequential(run), want);
    }
}

#[test]
fn parts_run_on_the_pool_of_their_steps_tokens_not_of_their_own_count() {
    for (n_tokens, team) in [(1, true), (DECODE_MAX_TOKENS + 1, false)] {
        for n_parts in [2, 4 * DECODE_MAX_TOKENS] {
            let mut parts = vec![0; n_parts];
            let picked = pools_picked(|| for_each_part_step(n_tokens, &mut parts, 1 << 15, |i, part| *part += i + 1));
            assert_eq!(parts, (1..=n_parts).collect::<Vec<_>>());
            assert_eq!((picked.0 > 0, picked.1 > 0), (team, !team), "{n_parts} parts of {n_tokens} tokens");
        }
    }
}

#[test]
fn few_elements_are_not_worth_a_region() {
    let mut rows = [0u8; 4];
    assert_eq!(pools_picked(|| for_each_row_step(&mut rows, 64, |r| *r += 1)), (0, 0));
    assert_eq!(rows, [1; 4]);
}
