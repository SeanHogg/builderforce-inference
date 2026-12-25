//! Tests of [`super`]: each task once per region, nesting, parking, panics, and the
//! region protocol: the claim word, the once-per-region report, the inline one-task
//! region, the time-based wait and the cache-line layout.

use super::*;
use std::sync::atomic::AtomicU32;

/// [`run`], retried while another test's region holds the team; `false` only when
/// there is no team at all.
pub(super) fn run_on_team(n: usize, job: &(dyn Fn(usize) + Sync)) -> bool {
    team().is_some() && {
        while !run(n, job) {
            std::thread::yield_now();
        }
        true
    }
}

#[test]
fn every_task_runs_exactly_once_across_many_regions() {
    for n in [0usize, 1, 3, 64, 1000] {
        let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        for _ in 0..50 {
            let ran = run(n, &|i| {
                hits[i].fetch_add(1, Relaxed);
            });
            if !ran {
                hits.iter().for_each(|h| {
                    h.fetch_add(1, Relaxed);
                });
            }
        }
        assert!(hits.iter().all(|h| h.load(Relaxed) == 50), "n={n}");
    }
}

/// Regression: a worker late from a small region read the next (larger) region's
/// `n_tasks` while the word still held the small region's epoch, claimed an index
/// past the small region's end and ran a task of the large region twice (the
/// golden greedy test panicked with "each task runs once").
#[test]
fn regression_a_small_region_followed_by_a_large_one_runs_each_task_once() {
    let hits: Vec<AtomicU32> = (0..64).map(|_| AtomicU32::new(0)).collect();
    for round in 0..4000 {
        let n = if round % 2 == 0 { 1 } else { 64 };
        hits.iter().for_each(|h| h.store(0, Relaxed));
        let job = |i: usize| {
            hits[i].fetch_add(1, Relaxed);
        };
        if !run_on_team(n, &job) {
            return;
        }
        assert!(hits[..n].iter().all(|h| h.load(Relaxed) == 1), "round {round}: a task ran twice or not at all");
        assert!(hits[n..].iter().all(|h| h.load(Relaxed) == 0), "round {round}: an index past n ran");
    }
}

#[test]
fn a_nested_region_is_refused_not_deadlocked() {
    let nested = AtomicU32::new(0);
    let ran = run_on_team(4, &|_| {
        if !run(2, &|_| ()) {
            nested.fetch_add(1, Relaxed);
        }
    });
    if ran {
        assert_eq!(nested.load(Relaxed), 4, "every nested call was refused");
    }
}

#[test]
fn workers_that_parked_wake_for_the_next_region() {
    std::thread::sleep(SPIN * 3);
    let count = AtomicU32::new(0);
    run_on_team(32, &|_| {
        count.fetch_add(1, Relaxed);
    });
    if team().is_some() {
        assert_eq!(count.load(Relaxed), 32);
    }
}

#[test]
fn a_panicking_task_is_re_raised_on_the_caller() {
    if team().is_none() {
        return;
    }
    let r = catch_unwind(|| run_on_team(8, &|i| assert!(i != 5, "task 5 fails")));
    let payload = r.expect_err("the task's panic reaches the caller");
    let msg = payload.downcast_ref::<String>().map(String::as_str).or_else(|| payload.downcast_ref::<&str>().copied()).unwrap_or_default();
    assert!(msg.contains("task 5 fails"), "the original payload is re-raised, got {msg:?}");
    let ok = AtomicU32::new(0);
    assert!(run_on_team(8, &|_| {
        ok.fetch_add(1, Relaxed);
    }));
    assert_eq!(ok.load(Relaxed), 8, "the team still works after a panic");
}

/// The text of a panic payload.
fn message(payload: &(dyn Any + Send)) -> &str {
    payload.downcast_ref::<String>().map(String::as_str).or_else(|| payload.downcast_ref::<&str>().copied()).unwrap_or_default()
}

/// A `'static` job and its per-task hit counters, for driving [`run_tasks`] directly.
fn counting_job(n: usize) -> (&'static [AtomicU32], &'static Job) {
    let hits: Box<[AtomicU32]> = (0..n).map(|_| AtomicU32::new(0)).collect();
    let hits: &'static [AtomicU32] = Box::leak(hits);
    let job: Box<Job> = Box::new(move |i: usize| {
        hits[i].fetch_add(1, Relaxed);
    });
    let job: &'static Job = Box::leak(job);
    (hits, job)
}

#[test]
fn stress_each_task_of_each_region_runs_once_with_its_own_regions_job() {
    let threads = crate::par::current_threads();
    let sizes = [2, 3, threads.saturating_sub(1).max(2), threads, threads + 1, 4 * threads, 64, 5];
    let slots: Vec<AtomicU64> = (0..64.max(4 * threads + 1)).map(|_| AtomicU64::new(0)).collect();
    for round in 0..20_000u64 {
        let n = sizes[round as usize % sizes.len()];
        let tag = round + 1;
        // Each task writes its own slot with this region's tag: a task run twice sees
        // its own tag, a task run with a stale job writes an older one.
        let job = |i: usize| {
            let before = slots[i].swap(tag, Relaxed);
            assert_ne!(before, tag, "round {round}: task {i} ran twice");
        };
        if !run_on_team(n, &job) {
            return;
        }
        for (i, slot) in slots.iter().enumerate() {
            let v = slot.load(Relaxed);
            if i < n {
                assert_eq!(v, tag, "round {round}: task {i} of {n} did not run with this region's job");
            } else {
                assert_ne!(v, tag, "round {round}: index {i} past n = {n} ran");
            }
        }
    }
}

#[test]
fn regions_below_at_and_above_the_thread_count_run_each_task_once() {
    let threads = crate::par::current_threads();
    for n in [0, 1, 2, threads.saturating_sub(1), threads, threads + 1, 3 * threads + 2, 257] {
        let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        for _ in 0..200 {
            let job = |i: usize| {
                hits[i].fetch_add(1, Relaxed);
            };
            if !run_on_team(n, &job) {
                return;
            }
        }
        assert!(hits.iter().all(|h| h.load(Relaxed) == 200), "n={n}: every task once per region");
    }
}

#[test]
fn an_empty_region_runs_nothing_and_succeeds() {
    if team().is_none() {
        return;
    }
    assert!(run_on_team(0, &|i| panic!("task {i} of an empty region ran")));
}

#[test]
fn regression_a_single_task_region_runs_inline_on_the_caller() {
    // regression: a one-task region woke every worker and waited for whichever thread
    // claimed it; now the caller runs it at once.
    let caller = std::thread::current().id();
    let ran_on = Mutex::new(None);
    if !run_on_team(1, &|i| {
        assert_eq!(i, 0);
        *ran_on.lock().unwrap() = Some(std::thread::current().id());
    }) {
        return;
    }
    assert_eq!(*ran_on.lock().unwrap(), Some(caller));
}

#[test]
fn regression_a_nested_call_inside_a_single_task_region_is_refused() {
    let refused = AtomicU32::new(0);
    if !run_on_team(1, &|_| {
        if !run(4, &|_| ()) {
            refused.fetch_add(1, Relaxed);
        }
    }) {
        return;
    }
    assert_eq!(refused.load(Relaxed), 1, "the inline region still holds the team");
}

#[test]
fn a_panic_in_a_single_task_region_reaches_the_caller_and_the_team_recovers() {
    if team().is_none() {
        return;
    }
    let r = catch_unwind(|| run_on_team(1, &|_| panic!("the solo task fails")));
    let payload = r.expect_err("the panic reaches the caller");
    assert!(message(&*payload).contains("the solo task fails"), "got {:?}", message(&*payload));
    let ok = AtomicU32::new(0);
    assert!(run_on_team(16, &|_| {
        ok.fetch_add(1, Relaxed);
    }));
    assert_eq!(ok.load(Relaxed), 16);
}

#[test]
fn when_every_task_panics_one_payload_is_re_raised_and_every_task_still_ran() {
    if team().is_none() {
        return;
    }
    let ran = AtomicU32::new(0);
    let r = catch_unwind(AssertUnwindSafe(|| {
        run_on_team(16, &|i| {
            ran.fetch_add(1, Relaxed);
            panic!("boom {i}");
        })
    }));
    let payload = r.expect_err("a panic reaches the caller");
    assert!(message(&*payload).starts_with("boom "), "got {:?}", message(&*payload));
    assert_eq!(ran.load(Relaxed), 16, "a panic does not stop the region's other tasks");
    let ok = AtomicU32::new(0);
    assert!(run_on_team(16, &|_| {
        ok.fetch_add(1, Relaxed);
    }));
    assert_eq!(ok.load(Relaxed), 16, "the panic flag was cleared for the next region");
}

#[test]
fn regression_an_oversized_region_is_refused_without_running_a_task() {
    // regression: a region past the claim word's index range asserted; it now falls
    // back (`false`) like a busy team.
    assert!(!run(MAX_TASKS + 1, &|i| panic!("task {i} of an oversized region ran")));
}

#[test]
fn regression_run_tasks_counts_locally_and_leaves_done_to_one_report() {
    // regression: every finished task was its own RMW of `done`, on the line the owner
    // polls; a thread now runs its claims and its caller reports the count once.
    let s = Shared::new(0);
    let (hits, job) = counting_job(7);
    // SAFETY: no other thread sees `s`.
    unsafe { *s.job.get() = Some(job as *const Job) };
    s.claim.store(7 << 32, Release);
    assert_eq!(run_tasks(&s), 7);
    assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
    assert_eq!(s.done.load(Relaxed), 0, "run_tasks does not touch done");
}

#[test]
fn regression_the_thread_that_takes_the_last_index_does_not_claim_again() {
    let s = Shared::new(0);
    let (_, job) = counting_job(4);
    // SAFETY: no other thread sees `s`.
    unsafe { *s.job.get() = Some(job as *const Job) };
    s.claim.store(4 << 32, Release);
    assert_eq!(run_tasks(&s), 4);
    assert_eq!(s.claim.load(Relaxed), 4 << 32 | 4, "no overshoot after the last index");
}

#[test]
fn regression_a_claim_on_an_exhausted_word_runs_and_reads_nothing() {
    // A worker late from a finished region claims on its exhausted word: an overshoot.
    // `job` is unset here, so reading it would panic.
    let s = Shared::new(0);
    s.claim.store(3 << 32 | 3, Release);
    assert_eq!(run_tasks(&s), 0);
    assert_eq!(s.claim.load(Relaxed), 3 << 32 | 4, "one overshoot, in the index half");
}

#[test]
fn regression_a_claim_pairs_its_index_with_its_own_regions_count() {
    // regression: the count was read apart from the index, so a late worker paired a
    // small region's index with the next region's larger count. Here a 1-task region
    // that is exhausted, then a 5-task region: claims take exactly the 5 new tasks.
    let s = Shared::new(0);
    s.claim.store(1 << 32 | 1, Release);
    assert_eq!(run_tasks(&s), 0, "the old region's word is exhausted");
    let (hits, job) = counting_job(5);
    // SAFETY: no other thread sees `s`.
    unsafe { *s.job.get() = Some(job as *const Job) };
    s.claim.store(5 << 32, Release);
    assert_eq!(run_tasks(&s), 5);
    assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
}

#[test]
fn regression_waits_spin_by_time_not_by_check_count() {
    // regression: a wait yielded after 2048 checks, ~10 µs on aarch64, inside the
    // serial gap between two regions; it now spins for YIELD_AFTER of wall time.
    assert_eq!(phase(Duration::ZERO), Phase::Spin);
    assert_eq!(phase(YIELD_AFTER - Duration::from_nanos(1)), Phase::Spin);
    assert_eq!(phase(YIELD_AFTER), Phase::Yield);
    assert_eq!(phase(SPIN), Phase::Yield);
    assert_eq!(phase(SPIN + Duration::from_nanos(1)), Phase::Park);
    assert!(YIELD_AFTER < SPIN);

    let t0 = Instant::now();
    let mut wait = Wait::default();
    let phases: Vec<Phase> = (0..4096).map(|_| wait.check()).collect();
    if t0.elapsed() < YIELD_AFTER {
        assert!(phases.iter().all(|&p| p == Phase::Spin), "4096 quick checks still spin");
    }
}

#[test]
fn a_long_wait_stops_spinning() {
    let mut wait = Wait::default();
    for _ in 0..CLOCK_EVERY {
        wait.check();
    }
    std::thread::sleep(YIELD_AFTER * 2);
    let last = (0..CLOCK_EVERY).map(|_| wait.check()).last();
    assert_ne!(last, Some(Phase::Spin), "after YIELD_AFTER the wait yields (or parks)");
}

#[test]
fn regression_the_hot_words_each_sit_on_their_own_cache_line() {
    // regression: the claim word, the task count, `done` and the panic flag shared one
    // line that every idle worker polled, so each claim and each completion invalidated
    // it under every spinner.
    use std::mem::{align_of, offset_of, size_of};
    assert_eq!((align_of::<Padded<AtomicU64>>(), size_of::<Padded<AtomicU64>>()), (128, 128));
    assert_eq!((align_of::<Padded<AtomicUsize>>(), size_of::<Padded<AtomicUsize>>()), (128, 128));
    assert_eq!(size_of::<Padded<UnsafeCell<Option<*const Job>>>>(), 128);
    let hot = [offset_of!(Shared, go), offset_of!(Shared, claim), offset_of!(Shared, done), offset_of!(Shared, job)];
    for (a, &x) in hot.iter().enumerate() {
        assert!(x.is_multiple_of(128), "field {a} starts a line");
        for &y in &hot[a + 1..] {
            assert!(x.abs_diff(y) >= 128, "two hot words share a line");
        }
    }
    assert!(align_of::<Shared>() >= 128, "the Arc allocation keeps the lines aligned");
}
