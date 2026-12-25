//! Tests of [`super`].

use super::*;

#[test]
fn shapes_match_sequential() {
    for pool in [Pool::for_tokens(1), Pool::for_tokens(512)] {
        let mut c = vec![0usize; 6];
        for_each_chunk_indexed(pool, &mut c, 2, |i, ch| ch.fill(i));
        assert_eq!(c, vec![0, 0, 1, 1, 2, 2]);

        assert_eq!(map(pool, &[1, 2, 3], |x| x + 1), vec![2, 3, 4]);
        assert_eq!(zip_map(pool, &[1, 2], &[10, 20], |a, b| a + b), vec![11, 22]);
    }
}

#[test]
fn thread_count_prefers_env_then_physical_then_logical() {
    assert_eq!(choose_threads(Some("6"), None, Some(8), 16), 6);
    assert_eq!(choose_threads(Some(" 3 "), None, None, 16), 3);
    assert_eq!(choose_threads(Some("0"), None, Some(8), 16), 8, "0 is not a count");
    assert_eq!(choose_threads(Some("lots"), None, Some(8), 16), 8, "garbage falls through");
    assert_eq!(choose_threads(None, None, Some(8), 16), 8);
    assert_eq!(choose_threads(None, None, None, 16), 16);
    assert_eq!(choose_threads(None, None, Some(0), 12), 12);
    assert_eq!(choose_threads(None, None, None, 0), 1);
    assert_eq!(choose_threads(Some("32"), None, Some(8), 16), 32, "an explicit request may oversubscribe");
}

#[test]
fn rayon_num_threads_is_the_fallback_after_bfi_threads() {
    assert_eq!(choose_threads(None, Some("5"), Some(8), 16), 5);
    assert_eq!(choose_threads(Some("3"), Some("5"), Some(8), 16), 3, "BFI_THREADS wins");
    assert_eq!(choose_threads(Some("x"), Some("5"), Some(8), 16), 5, "invalid BFI_THREADS falls to RAYON_NUM_THREADS");
    assert_eq!(choose_threads(None, Some("0"), Some(8), 16), 8);
}

#[test]
fn physical_is_clamped_to_logical_and_requests_to_4x_logical() {
    // `sysinfo` reports host cores; a cgroup / affinity limit shows only in `logical`.
    assert_eq!(choose_threads(None, None, Some(64), 2), 2);
    assert_eq!(choose_threads(Some("1000"), None, Some(8), 16), MAX_OVERSUBSCRIBE * 16);
    assert_eq!(choose_threads(None, Some("1000"), None, 2), MAX_OVERSUBSCRIBE * 2);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn init_global_pool_is_idempotent_and_matches_rayon() {
    let n = init_global_pool();
    assert!(n >= 1);
    assert_eq!(init_global_pool(), n);
    assert_eq!(rayon::current_num_threads(), n);
}

#[test]
fn the_pool_is_the_decode_sized_predicate() {
    for n in 0..=4 * DECODE_MAX_TOKENS {
        assert_eq!(Pool::for_tokens(n).is_team(), decode_sized(n), "n={n}");
    }
    assert!(Pool::for_tokens(1).is_team());
    assert!(Pool::for_tokens(5).is_team(), "a spec-decode verify batch is decode-sized");
    assert!(!Pool::for_tokens(512).is_team());
    assert_eq!(task_len_for(1024, 1, 8), 32);
    assert_eq!(task_len_for(10, 16, 8), 16);
    assert_eq!(task_len_for(0, 0, 0), 1);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn regression_every_region_picks_its_pool_from_its_token_count() {
    // regression: matmuls of a 2..=8-token step ran on the team while that step's
    // attention, its activation quantizing, transposes and wide elementwise ops ran on
    // rayon (`n == 1` decided, or no pool at all), so both thread sets spun. Every
    // parallel helper's call site must pass `Pool::for_tokens(<the step's token count>)`.
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut sites = std::collections::BTreeMap::<&str, usize>::new();
    let mut stack = vec![src];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs") || path.ends_with("par.rs") || path.ends_with("par_tests.rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            for helper in ["for_each_task", "for_each_index", "for_each_chunk_indexed", "map", "zip_map"] {
                let call = format!("par::{helper}(");
                for (at, _) in text.match_indices(&call) {
                    let args = &text[at + call.len()..];
                    let arg = token_count_arg(args).unwrap_or_else(|| panic!("{}: {call} not sized by Pool::for_tokens", path.display()));
                    assert!(is_token_count(arg), "{}: {call}Pool::for_tokens({arg}) is not a token count", path.display());
                    *sites.entry(helper).or_default() += 1;
                }
            }
        }
    }
    assert!(sites.values().sum::<usize>() >= 10, "gemv, qmatmul, attention, quantize, transposes, f32 matmul, elementwise: {sites:?}");
}

/// The argument of a leading `par::Pool::for_tokens(…)` in `args`, to its matching `)`.
#[cfg(not(target_arch = "wasm32"))]
fn token_count_arg(args: &str) -> Option<&str> {
    let rest = args.strip_prefix("par::Pool::for_tokens(")?;
    let mut depth = 1;
    for (i, c) in rest.char_indices() {
        depth += match c {
            '(' => 1,
            ')' => -1,
            _ => 0,
        };
        if depth == 0 {
            return Some(&rest[..i]);
        }
    }
    None
}

/// A step's token count: one token (the gemv), or a name for the step's tokens.
#[cfg(not(target_arch = "wasm32"))]
fn is_token_count(arg: &str) -> bool {
    arg == "1" || arg == "tq" || arg.ends_with("n_tokens") || arg == "n_rows" || (arg.starts_with("tokens(") && arg.ends_with(')'))
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn regression_windowed_attention_sizes_its_pool_from_the_step_not_the_chunk() {
    // regression: `attend_window` sized its regions by `tq`, which for a chunk of a
    // windowed prefill is the chunk's rows, not the step's tokens (`KeyWindow::n_tokens`).
    // `tq` passes the general guard above, so attention's regions are held to more here.
    let text = include_str!("cpu/attention.rs");
    let args: Vec<_> = text.match_indices("par::Pool::for_tokens(").map(|(at, _)| token_count_arg(&text[at..])).collect();
    assert_eq!(args, [Some("n_tokens"); 2], "one query, and many");
    assert!(text.contains("let n_tokens = step_tokens(tq, window);"), "n_tokens is the step's count");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn the_token_count_check_refuses_other_arguments() {
    assert_eq!(token_count_arg("par::Pool::for_tokens(tokens(x)), x_f"), Some("tokens(x)"));
    assert_eq!(token_count_arg("par::Pool::for_tokens(s.n_tokens), t"), Some("s.n_tokens"));
    assert_eq!(token_count_arg("pool, xs"), None);
    assert!(is_token_count("s.n_tokens") && is_token_count("tq") && is_token_count("1") && is_token_count("tokens(x)"));
    assert!(!is_token_count("n_out") && !is_token_count("16") && !is_token_count("xs.len()"));
}

#[test]
fn with_sequential_turns_parallelism_off_and_restores_it() {
    assert_eq!(parallel(), cfg!(any(not(target_arch = "wasm32"), target_feature = "atomics")));
    with_sequential(|| {
        assert!(!parallel());
        with_sequential(|| assert!(!parallel()));
        assert!(!parallel());
    });
    assert_eq!(parallel(), cfg!(any(not(target_arch = "wasm32"), target_feature = "atomics")));
}

#[test]
fn for_each_index_runs_every_index_exactly_once_on_either_pool() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    for pool in [Pool::for_tokens(1), Pool::for_tokens(DECODE_MAX_TOKENS + 1)] {
        for n in [0, 1, 2, 7, current_threads(), 4 * current_threads() + 3] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            for_each_index(pool, n, &|i| {
                hits[i].fetch_add(1, Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1), "n {n}");
            let seq: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            with_sequential(|| for_each_index(pool, n, &|i| {
                seq[i].fetch_add(1, Relaxed);
            }));
            assert!(seq.iter().all(|h| h.load(Relaxed) == 1), "sequential n {n}");
        }
    }
}

#[test]
fn regression_for_each_task_gives_each_task_to_exactly_one_call() {
    // regression: for_each_task now runs through for_each_index (its tasks in slots taken
    // by index); every task must still reach `f` once, on either pool.
    for pool in [Pool::for_tokens(1), Pool::for_tokens(DECODE_MAX_TOKENS + 1)] {
        let n = 4 * current_threads() + 1;
        let mut out = vec![0usize; n];
        let tasks: Vec<(usize, &mut usize)> = out.iter_mut().enumerate().collect();
        for_each_task(pool, tasks, |(i, o)| *o += i + 1);
        assert_eq!(out, (1..=n).collect::<Vec<_>>());
    }
}

#[test]
fn empty_region_runs_on_either_pool_and_any_task_count() {
    // `decode_profile` times these: the team (a decode step) and rayon (a prefill).
    for n_tokens in [1, DECODE_MAX_TOKENS + 1] {
        for n_tasks in [0, 1, 2, current_threads(), 4 * current_threads()] {
            empty_region(n_tokens, n_tasks);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn an_index_region_says_when_the_team_was_busy() {
    // What keeps a region that lost the team out of the decode timings: `false` for one
    // nested in a team task, `true` for one the team took. Other tests may hold the team, so
    // each region is tried until it gets it.
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    if current_threads() < 2 {
        return;
    }
    let team = Pool::for_tokens(1);
    let until_taken = |region: &dyn Fn() -> bool| (0..100_000).any(|_| region() || {
        std::thread::yield_now();
        false
    });
    assert!(until_taken(&|| for_each_index(team, 4, &|_| {})), "an idle team takes the region");
    let nested_true = AtomicUsize::new(0);
    let outer_ran = until_taken(&|| {
        nested_true.store(0, Relaxed);
        for_each_index(team, 4, &|_| {
            nested_true.fetch_add(usize::from(for_each_index(team, 4, &|_| {})), Relaxed);
        })
    });
    assert!(outer_ran, "the team takes the outer region");
    assert_eq!(nested_true.load(Relaxed), 0, "a region nested in a team task finds the team busy");
    assert!(for_each_index(Pool::for_tokens(DECODE_MAX_TOKENS + 1), 4, &|_| {}), "a prefill region never asks for the team");
}
