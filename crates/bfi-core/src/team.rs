//! A persistent, spinning thread team for the short parallel regions of a decode step.
//!
//! A qwen3 decode step runs five parallel regions per layer (the fused Q/K/V GEMV,
//! attention, the output projection + residual, gate/up + SwiGLU, down + residual) and
//! one for the lm_head: 141 per token on Qwen3-0.6B's 28 layers, each a few to a few
//! tens of µs of work. On rayon each one is a fork-join, and when the serial work
//! between two of them (a norm, RoPE, the sampler) outlasts rayon's brief spin, its
//! workers go to sleep and the next region pays an OS wake-up per thread. The team's
//! workers instead SPIN between regions for up to [`SPIN`] (parking after that, so an
//! idle process does not burn CPU), so a region starts in about the time it takes one
//! cache line to travel from the caller to each worker.
//!
//! One region at a time: [`run`] takes the team with `try_lock`; a nested or
//! concurrent caller (a task that itself calls `run`, a second engine thread) gets
//! `false` and runs its tasks some other way. A task that panics is reported by
//! re-raising its panic on the calling thread.
//!
//! # The region protocol
//!
//! The caller (the region's *owner*) works as participant 0. Three words carry a
//! region, each alone on its cache line ([`Padded`]), so the traffic of one never
//! evicts the line another thread is polling:
//!
//! - `claim` = `n_tasks << 32 | next index`. Every participant claims a task with one
//!   `fetch_add(1)`, which cannot fail (no compare-exchange retry under contention). The
//!   word it returns pairs an index with the task count of the region it was taken
//!   from, in one atomic read, so the claim took a task exactly when `index < n_tasks`.
//!   That is the guard against a worker late from an earlier region: its claim either
//!   lands on that region's exhausted word (an overshoot, which runs and reads nothing)
//!   or takes a real task of the live region, which it then runs with the live region's
//!   job, and counts in the live region. The live region cannot end, and its job cannot
//!   be replaced, before that task is counted done. (The design before this one packed
//!   an epoch with the index but read `n_tasks` from a second word, and a worker late
//!   from a small region paired its epoch with the next, larger region's count and ran
//!   a task twice: `regression_a_small_region_followed_by_a_large_one_runs_each_task_once`.)
//! - `go` = the region's epoch, stored by the owner once per region after `claim`. It is
//!   the only word an idle worker polls.
//! - `done` = the tasks the workers have finished. A worker adds its count ONCE, when
//!   its claims run out, not once per task; the owner counts its own tasks locally and
//!   waits for `done + mine == n_tasks`.
//!
//! A one-task region runs on the caller without waking anyone. A waiting thread spins
//! on the arch's pause hint for [`YIELD_AFTER`] (a time, not a check count), then
//! yields its core between checks; an idle worker parks after [`SPIN`].
//!
//! **Team tasks must not call rayon**, and prefill does not run here: every region of a
//! decode-sized step (a decode, a spec-decode verify batch, a small chunk:
//! `par::decode_sized`) uses the team, longer steps use rayon (`par::Pool::for_tokens`,
//! the one place the choice is made), so only one set of threads spins for work at a
//! time.

use std::any::Any;
use std::cell::UnsafeCell;
use std::ops::Deref;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::Thread;
use std::time::{Duration, Instant};

/// How long an idle worker waits for the next region before it parks.
const SPIN: Duration = Duration::from_millis(2);
/// How long a waiting thread spins on the pause hint before it starts yielding its core
/// between checks. A time, not a check count: one pause is a few ns on one core and
/// ~40 ns on another, and the former count (2048 checks) ran out after ~10 µs on
/// aarch64, inside the serial gap between two regions of one token, so every region
/// start could wait out a `sched_yield`.
const YIELD_AFTER: Duration = Duration::from_micros(200);
/// Checks a wait loop makes between two reads of the clock, so its hot path reads none.
const CLOCK_EVERY: u32 = 64;

/// What a wait loop does after waiting a while ([`phase`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Pause hint, check again.
    Spin,
    /// Give the core to another runnable thread, check again.
    Yield,
    /// A worker parks (the owner, which never parks, yields).
    Park,
}

/// The [`Phase`] of a wait that has lasted `idle`.
fn phase(idle: Duration) -> Phase {
    if idle < YIELD_AFTER {
        Phase::Spin
    } else if idle <= SPIN {
        Phase::Yield
    } else {
        Phase::Park
    }
}

/// One wait loop's clock: how long it has waited, read every [`CLOCK_EVERY`] checks
/// (counted from the first read, so it runs at most one clock interval behind).
#[derive(Default)]
struct Wait {
    checks: u32,
    since: Option<Instant>,
    idle: Duration,
}

impl Wait {
    /// Count one check; the [`Phase`] the loop is in.
    #[inline]
    fn check(&mut self) -> Phase {
        self.checks = self.checks.wrapping_add(1);
        if self.checks.is_multiple_of(CLOCK_EVERY) {
            let now = Instant::now();
            self.idle = now.duration_since(*self.since.get_or_insert(now));
        }
        phase(self.idle)
    }
}

/// Wait between two checks: the arch's spin hint (Rust's `spin_loop`: `pause` on x86,
/// `isb` on aarch64, both a short stall that frees the pipeline without leaving the
/// core), or a yield once the wait is long.
#[inline]
fn pause(p: Phase) {
    match p {
        Phase::Spin => std::hint::spin_loop(),
        Phase::Yield | Phase::Park => std::thread::yield_now(),
    }
}

/// `T` alone on its cache line: 128 bytes covers the adjacent-line prefetch pairs of
/// x86 and the 128-byte lines of Apple cores (Neoverse lines are 64).
#[repr(align(128))]
struct Padded<T>(T);

impl<T> Deref for Padded<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

type Job = dyn Fn(usize) + Sync;

/// The index half of `claim`.
const INDEX: u64 = 0xffff_ffff;

/// Most tasks a region holds. The index half of `claim` also absorbs every claim that
/// overshoots the region (at most two per thread per region: see [`run_tasks`]), and
/// with `n_tasks ≤ 2^31` it stays below 2^32, never carrying into the count half.
const MAX_TASKS: usize = 1 << 31;

struct Shared {
    /// The live region's epoch (0 before the first): stored only by the owner, once per
    /// region, after `claim`. The one word idle workers poll.
    go: Padded<AtomicU64>,
    /// `n_tasks << 32 | next task index` of the live region (see the module docs).
    claim: Padded<AtomicU64>,
    /// Tasks of the live region finished by the workers, each worker adding its count
    /// once per region.
    done: Padded<AtomicUsize>,
    /// The live region's job; written only while no task of any region can be claimed.
    job: Padded<UnsafeCell<Option<*const Job>>>,
    /// Whether a task of the live region panicked (written only on that cold path).
    panicked: AtomicBool,
    /// The first panic payload of the live region, re-raised by its owner.
    payload: Mutex<Option<Box<dyn Any + Send>>>,
    /// Whether worker `w` is parked, or about to park.
    parked: Vec<AtomicBool>,
}

// SAFETY: `job` is written by the single region owner (holding `Team::lock`) before it
// publishes the region with a Release store of `claim`, and read by a worker only after
// a claim (an Acquire RMW of `claim`) took one of that region's tasks; the owner does not
// write it again before that task is counted done (`run` waits for every task).
unsafe impl Sync for Shared {}
// SAFETY: the raw job pointer is only dereferenced under the protocol above.
unsafe impl Send for Shared {}

impl Shared {
    fn new(n_workers: usize) -> Self {
        Shared {
            go: Padded(AtomicU64::new(0)),
            claim: Padded(AtomicU64::new(0)),
            done: Padded(AtomicUsize::new(0)),
            job: Padded(UnsafeCell::new(None)),
            panicked: AtomicBool::new(false),
            payload: Mutex::new(None),
            parked: (0..n_workers).map(|_| AtomicBool::new(false)).collect(),
        }
    }
}

struct Team {
    shared: Arc<Shared>,
    workers: Vec<Thread>,
    /// Held by a region's owner; the last region's epoch.
    lock: Mutex<u64>,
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
    let shared = Arc::new(Shared::new(n_workers));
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
        seen = wait_for_region(s, w, seen);
        let ran = run_tasks(s);
        if ran > 0 {
            // Release: publishes these tasks' writes (and a panic's flag) to the owner,
            // whose Acquire load of `done` reads this RMW or a later one; every write of
            // `done` after the owner's reset is an RMW, so each report heads a release
            // sequence the owner's final read is part of.
            s.done.fetch_add(ran, Release);
        }
    }
}

/// Wait until a region other than `seen` is published (parking after [`SPIN`]); its
/// epoch.
fn wait_for_region(s: &Shared, w: usize, seen: u64) -> u64 {
    let mut wait = Wait::default();
    loop {
        // Acquire: pairs with the owner's store of `go`, so the claims that follow read
        // the region's `claim` word (stored before `go`) or a later one, and this worker
        // joins the region it was woken for. Safety does not rest on it: a claim on an
        // older, exhausted word only overshoots.
        let epoch = s.go.load(Acquire);
        if epoch != seen {
            return epoch;
        }
        match wait.check() {
            Phase::Park => {
                // SeqCst, with the owner's SeqCst store of `go` and SeqCst load of
                // `parked[w]`: in their single total order either this load of `go` sees
                // the new region or the owner's load sees `parked[w]` and unparks this
                // thread (Dekker), so a wake-up cannot be lost.
                s.parked[w].store(true, SeqCst);
                if s.go.load(SeqCst) == seen {
                    std::thread::park();
                }
                // Relaxed: a stale `true` costs one spurious `unpark` (a token that makes
                // a later `park` return at once, and the loop checks again), nothing more.
                s.parked[w].store(false, Relaxed);
            }
            p => pause(p),
        }
    }
}

/// Claim and run tasks of the live region until its indices run out; how many this
/// thread ran. Every task one call runs is of one region: a region cannot end while
/// this thread holds tasks it has not reported (its owner waits for them), so `claim`
/// is not rewritten under it. Each call overshoots at most once (its last claim), so a
/// region's word takes at most two overshoots per thread: one from a call begun for an
/// earlier region, one from the call begun for it.
fn run_tasks(s: &Shared) -> usize {
    let mut cached: Option<*const Job> = None;
    let mut ran = 0;
    loop {
        // Acquire: a claim that takes a task reads the owner's Release store of the
        // region's word or a later claim (every other write of `claim` is this RMW, so
        // they continue that store's release sequence): it synchronizes with the owner
        // and sees the region's `job`. No Release: nobody reads what a claimer wrote
        // before claiming.
        let word = s.claim.fetch_add(1, Acquire);
        let (n, i) = ((word >> 32) as usize, (word & INDEX) as usize);
        if i >= n {
            return ran;
        }
        // SAFETY: the claim took task `i` of a live region (one atomic read paired `i`
        // with that region's `n`), whose owner wrote `job` before publishing `claim` and
        // does not write it again before this task is counted done (see `Shared`).
        let job = *cached.get_or_insert_with(|| unsafe { *s.job.get() }.expect("a published region has a job"));
        // SAFETY: as above, the job outlives every claimed task of its region.
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| unsafe { (*job)(i) })) {
            s.payload.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(payload);
            // Relaxed: reaches the owner through this thread's Release report of `done`
            // (or, on the owner, program order).
            s.panicked.store(true, Relaxed);
        }
        ran += 1;
        if i + 1 == n {
            // The last index: no task is left to claim, so skip the overshoot.
            return ran;
        }
    }
}

/// Run `job(i)` for every `i < n_tasks` on the team (the caller works too) and return
/// once all are done: `true`. `false`, running nothing, when there is no team (one
/// thread), it is busy with another region, or the region exceeds [`MAX_TASKS`].
pub(crate) fn run(n_tasks: usize, job: &(dyn Fn(usize) + Sync)) -> bool {
    let Some(team) = team() else { return false };
    if n_tasks > MAX_TASKS {
        return false;
    }
    let mut epoch = match team.lock.try_lock() {
        Ok(g) => g,
        // A task panicked in an earlier region (re-raised there); the team is sound.
        Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    if n_tasks <= 1 {
        // Nothing to share: the caller runs it without waking the team (holding the
        // lock, so a nested call is still refused). A panic unwinds from here as it is.
        (0..n_tasks).for_each(job);
        return true;
    }
    let s = &*team.shared;
    *epoch += 1;
    let e = *epoch;
    // SAFETY: the lifetime is erased for the workers; this function does not return
    // before every task of the region is done, and the next owner writes `job` only
    // after that.
    let ptr: *const Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static Job>(job) };
    // SAFETY: no thread reads `job` now: every task of the previous region was counted
    // done before its `run` returned (this thread took the lock after that), and a claim
    // on its exhausted word reads no job.
    unsafe { *s.job.get() = Some(ptr) };
    // Relaxed: after every report of the previous region in `done`'s modification order
    // (its owner read them all before releasing the lock this thread acquired), and
    // before every report of this region (a report follows a claim that read the
    // Release store of `claim` below).
    s.done.store(0, Relaxed);
    // Release: publishes `job` and the reset `done` to every claim that reads this word.
    s.claim.store((n_tasks as u64) << 32, Release);
    // SeqCst: Release for the workers' Acquire load (they then claim on this region's
    // word or a later one), and the owner's store of the park handshake.
    s.go.store(e, SeqCst);
    for (w, t) in team.workers.iter().enumerate() {
        // SeqCst: the owner's load of the park handshake (see `wait_for_region`).
        if s.parked[w].load(SeqCst) {
            t.unpark();
        }
    }
    let mine = run_tasks(s);
    let mut wait = Wait::default();
    // Acquire: synchronizes with every worker's Release report, so their tasks' writes
    // and a panic's flag are visible once the count is complete.
    while s.done.load(Acquire) + mine < n_tasks {
        pause(wait.check());
    }
    // Relaxed: a worker's flag is visible through the Acquire above, this thread's own
    // through program order.
    if s.panicked.load(Relaxed) {
        // Relaxed: the next owner reads it after taking the lock this thread releases.
        s.panicked.store(false, Relaxed);
        let payload = s.payload.lock().unwrap_or_else(PoisonError::into_inner).take();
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
}

#[cfg(test)]
#[path = "team_tests.rs"]
mod protocol_tests;
