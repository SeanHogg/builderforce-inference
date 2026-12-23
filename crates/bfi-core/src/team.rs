//! A persistent, spinning thread team for the short parallel regions of a decode step.
//!
//! A decode step runs ~150 small parallel regions per token (each a few tens of µs of
//! work). On rayon each one is a fork-join, and when the serial work between two of
//! them (a norm, attention at a short context, the sampler) outlasts rayon's brief
//! spin, its workers go to sleep and the next region pays an OS wake-up per thread.
//! The team's workers instead SPIN between regions for up to [`SPIN`] (parking after
//! that, so an idle process does not burn CPU), so a region starts in about the time
//! it takes to publish one atomic word.
//!
//! One region at a time: [`run`] takes the team with `try_lock`; a nested or
//! concurrent caller (a task that itself calls `run`, a second engine thread) gets
//! `false` and runs its tasks some other way. Tasks are claimed dynamically from one
//! atomic word that packs the region's epoch with the next task index, so a worker
//! late from an earlier region can never claim a task of the current one. A task that
//! panics is reported by re-raising its panic on the calling thread.
//!
//! **Team tasks must not call rayon**, and prefill does not run here: every region of a
//! decode-sized step (a decode, a spec-decode verify batch, a small chunk:
//! `par::decode_sized`) uses the team, longer steps use rayon (`par::Pool::for_tokens`,
//! the one place the choice is made), so only one set of threads spins for work at a
//! time. A spinning thread yields its core after
//! [`YIELD_AFTER`] checks, so a busy machine gets its cores back between regions.

use std::any::Any;
use std::cell::UnsafeCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

/// How long an idle worker spins for the next region before it parks.
const SPIN: Duration = Duration::from_millis(2);
/// Busy checks a waiting thread makes before it starts yielding its core between them.
const YIELD_AFTER: u32 = 2048;

/// One check of a wait loop: a pause instruction for the first [`YIELD_AFTER`] checks,
/// then a yield (another runnable thread may have this core).
#[inline]
fn backoff(spins: u32) {
    if spins < YIELD_AFTER {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}

type Job = dyn Fn(usize) + Sync;

/// Task-index bits of a closed region: above every region's `n_tasks`, so nothing in
/// it can be claimed.
const CLOSED: u64 = 0xffff_ffff;

struct Shared {
    /// `epoch << 32 | next task index` of the current region.
    word: AtomicU64,
    /// Tasks in the current region.
    n_tasks: AtomicUsize,
    /// Tasks of the current region finished (or panicked).
    done: AtomicUsize,
    panicked: AtomicBool,
    /// The first panic payload of the current region, re-raised by its owner.
    payload: Mutex<Option<Box<dyn Any + Send>>>,
    /// The current region's job; written only while `word` publishes no claimable task.
    job: UnsafeCell<Option<*const Job>>,
    parked: Vec<AtomicBool>,
}

// SAFETY: `job` is written by the single region owner (holding `Team::lock`) before it
// publishes the region with a Release store of `word`, and read by workers only after
// an Acquire load of `word` that shows the region; it is never written while a task of
// the region it names can still be claimed (the owner waits for `done == n_tasks`).
unsafe impl Sync for Shared {}
// SAFETY: the raw job pointer is only dereferenced under the protocol above.
unsafe impl Send for Shared {}

struct Team {
    shared: Arc<Shared>,
    workers: Vec<Thread>,
    lock: Mutex<u32>,
}

fn team() -> Option<&'static Team> {
    static TEAM: OnceLock<Option<Team>> = OnceLock::new();
    TEAM.get_or_init(|| {
        let n = crate::par::current_threads();
        (n > 1).then(|| spawn(n - 1))
    })
    .as_ref()
}

fn spawn(n_workers: usize) -> Team {
    let shared = Arc::new(Shared {
        word: AtomicU64::new(0),
        n_tasks: AtomicUsize::new(0),
        done: AtomicUsize::new(0),
        panicked: AtomicBool::new(false),
        payload: Mutex::new(None),
        job: UnsafeCell::new(None),
        parked: (0..n_workers).map(|_| AtomicBool::new(false)).collect(),
    });
    let workers = (0..n_workers)
        .map(|w| {
            let s = Arc::clone(&shared);
            std::thread::Builder::new()
                .name(format!("bfi-team-{w}"))
                .spawn(move || worker(&s, w))
                .expect("spawn a decode team thread")
                .thread()
                .clone()
        })
        .collect();
    Team { shared, workers, lock: Mutex::new(0) }
}

fn worker(s: &Shared, w: usize) {
    let mut seen = 0u64;
    loop {
        let spin_from = Instant::now();
        let mut spins = 0u32;
        let word = loop {
            let word = s.word.load(Acquire);
            if word >> 32 != seen {
                break word;
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(256) && spin_from.elapsed() > SPIN {
                s.parked[w].store(true, SeqCst);
                if s.word.load(SeqCst) >> 32 == seen {
                    std::thread::park();
                }
                s.parked[w].store(false, SeqCst);
                continue;
            }
            backoff(spins);
        };
        seen = word >> 32;
        claim_and_run(s, seen);
    }
}

/// Claim and run tasks of region `epoch` until none is left.
fn claim_and_run(s: &Shared, epoch: u64) {
    let n = s.n_tasks.load(Acquire) as u64;
    let mut cur = s.word.load(Acquire);
    while cur >> 32 == epoch && (cur & CLOSED) < n {
        match s.word.compare_exchange_weak(cur, cur + 1, AcqRel, Acquire) {
            Ok(_) => {
                let i = (cur & CLOSED) as usize;
                // SAFETY: the claim succeeded, so region `epoch` is live: its owner wrote
                // `job` before publishing it (Release / Acquire on `word`) and does not
                // write it again before this task is counted done (see `Shared`).
                let job = unsafe { *s.job.get() }.expect("a published region has a job");
                // SAFETY: as above, the job outlives every claimed task of its region.
                let r = catch_unwind(AssertUnwindSafe(|| unsafe { (*job)(i) }));
                if let Err(payload) = r {
                    let mut first = s.payload.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    first.get_or_insert(payload);
                    s.panicked.store(true, Release);
                }
                s.done.fetch_add(1, AcqRel);
                cur = s.word.load(Acquire);
            }
            Err(now) => cur = now,
        }
    }
}

/// Run `job(i)` for every `i < n_tasks` on the team (the caller works too) and return
/// once all are done: `true`. `false`, running nothing, when there is no team (one
/// thread) or it is busy with another region.
pub(crate) fn run(n_tasks: usize, job: &(dyn Fn(usize) + Sync)) -> bool {
    let Some(team) = team() else { return false };
    let mut epoch = match team.lock.try_lock() {
        Ok(g) => g,
        // A task panicked in an earlier region (re-raised there); the team is sound.
        Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    let s = &*team.shared;
    assert!(n_tasks < CLOSED as usize, "a region holds fewer than 2^32 - 1 tasks");
    // Close the previous region before `n_tasks` changes: a worker late from it still
    // holds its epoch, and with the new (larger) `n_tasks` it could otherwise claim an
    // index past the old region's end, running a task of this region twice.
    s.word.fetch_or(CLOSED, SeqCst);
    *epoch = epoch.wrapping_add(1).max(1);
    let e = u64::from(*epoch);
    // SAFETY: the lifetime is erased for the workers; this function does not return
    // before every task of the region is done, and the region is closed (all indices
    // claimed) before the next owner writes `job` again.
    let ptr: *const Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static Job>(job) };
    // SAFETY: no task of any region is claimable now (the previous one finished).
    unsafe { *s.job.get() = Some(ptr) };
    s.n_tasks.store(n_tasks, Release);
    s.done.store(0, Release);
    s.panicked.store(false, Release);
    s.word.store(e << 32, SeqCst);
    for (w, t) in team.workers.iter().enumerate() {
        if s.parked[w].load(SeqCst) {
            t.unpark();
        }
    }
    claim_and_run(s, e);
    let mut spins = 0u32;
    while s.done.load(Acquire) < n_tasks {
        spins = spins.saturating_add(1);
        backoff(spins);
    }
    if s.panicked.load(Acquire) {
        let payload = s.payload.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        drop(epoch);
        resume_unwind(payload.unwrap_or_else(|| Box::new("a decode team task panicked")));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    /// [`run`], retried while another test's region holds the team; `false` only when
    /// there is no team at all.
    fn run_on_team(n: usize, job: &(dyn Fn(usize) + Sync)) -> bool {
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
}
