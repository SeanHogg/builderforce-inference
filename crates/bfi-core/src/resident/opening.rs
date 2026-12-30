//! Something a driver does once per process and may never finish: requesting an adapter,
//! opening the device.
//!
//! It runs on a thread of its own, so a panic or a hang in the driver is that thread's.
//! Callers wait for it at most until its limit. Once one of them was told that the limit
//! passed it has failed for good, and a result that still arrives is dropped.
//! [`Opening::seen`] never waits. The thread may still be in the driver then, and can still
//! crash the process: [`Opening::keep_while_stuck`] keeps something until it is out.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use cubecl::profile::Instant;

use super::waited::Waited;
use crate::panic_message;

/// The two limits on opening the GPU. Their values are a JUDGEMENT, not measured on users'
/// machines: an adapter request usually takes up to hundreds of milliseconds, and a cold
/// driver a second or two to open a device (no shader is compiled yet: that is the first
/// launch's, under `wait.rs`). A limit hit by mistake costs the user the GPU until the app
/// restarts, so both are as long as they can be: `BfiEngine.create` requests the adapter and
/// then opens the device, and together they stay under the 30 s a host gives it.
pub(super) const ADAPTER_LIMIT: Duration = Duration::from_secs(10);
pub(super) const DEVICE_LIMIT: Duration = Duration::from_secs(18);

/// What a user can do about a GPU this process has lost for good, or never got to open.
pub(super) const RESTART: &str = "restart the app to use the GPU again";

/// How often a caller that waits looks again, so that a laptop sleeping through an open
/// costs two of these ([`Waited`]) and not the GPU.
const LOOK_EVERY: Duration = Duration::from_secs(1);

/// Where a run stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Stage<T> {
    Idle,
    Running(Waited),
    Done(Result<T, String>),
}

type Guards = Vec<Box<dyn Send>>;

pub(super) struct Opening<T> {
    /// Names the run in its errors.
    what: &'static str,
    limit: Duration,
    stage: Mutex<Stage<T>>,
    /// `Some` from when the run was given up on until it returns: what is kept until then.
    stuck: Mutex<Option<Guards>>,
    done: Condvar,
    clock: fn() -> Instant,
}

impl<T: Clone + Send + 'static> Opening<T> {
    pub(super) const fn new(what: &'static str, limit: Duration) -> Self {
        Self { what, limit, stage: Mutex::new(Stage::Idle), stuck: Mutex::new(None), done: Condvar::new(), clock: Instant::now }
    }

    fn lock(&self) -> MutexGuard<'_, Stage<T>> {
        self.stage.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_stuck(&self) -> MutexGuard<'_, Option<Guards>> {
        self.stuck.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Keeps `guard` until a run that was given up on returns; its thread then drops it, or
    /// never does when the process ends first. Gives it back when there is no such run.
    pub(super) fn keep_while_stuck(&self, guard: Box<dyn Send>) -> Result<(), Box<dyn Send>> {
        match &mut *self.lock_stuck() {
            Some(guards) => {
                guards.push(guard);
                Ok(())
            }
            None => Err(guard),
        }
    }

    /// The stage to tell a caller, a run past its limit turned into the failure it is.
    fn look(&self) -> MutexGuard<'_, Stage<T>> {
        let mut stage = self.lock();
        let over = match &mut *stage {
            Stage::Running(waited) => waited.look((self.clock)()) >= self.limit,
            _ => false,
        };
        if over {
            // Before the run can see that it was given up on: it needs the stage for that.
            *self.lock_stuck() = Some(Vec::new());
            *stage = Stage::Done(Err(format!(
                "{} did not finish within its limit of {} s; {RESTART}",
                self.what,
                self.limit.as_secs()
            )));
        }
        stage
    }

    /// Where the run stands now, without waiting for it.
    pub(super) fn seen(&self) -> Stage<T> {
        self.look().clone()
    }

    /// The run's result. The first caller starts it; everyone waits, up to its limit.
    pub(super) fn result(&'static self, run: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
        let mut stage = self.look();
        if matches!(*stage, Stage::Idle) {
            *stage = Stage::Running(Waited::new(LOOK_EVERY, (self.clock)()));
            let started = std::thread::Builder::new().name("bfi-gpu-open".into()).spawn(move || self.finish(run));
            if let Err(e) = started {
                *stage = Stage::Done(Err(format!("{} could not start: {e}", self.what)));
            }
        }
        loop {
            let left = match &*stage {
                Stage::Done(result) => return result.clone(),
                Stage::Running(waited) => self.limit.saturating_sub(waited.total()).min(LOOK_EVERY),
                Stage::Idle => unreachable!("started above, and never reset"),
            };
            drop(self.done.wait_timeout(stage, left).unwrap_or_else(PoisonError::into_inner));
            stage = self.look();
        }
    }

    fn finish(&self, run: impl FnOnce() -> Result<T, String>) {
        // Dropped last: a result nobody wants goes back to the driver first.
        let _returned = Returned(&self.stuck);
        let result = catch_unwind(AssertUnwindSafe(run))
            .unwrap_or_else(|panic| Err(format!("{} panicked: {}", self.what, panic_message(&*panic))));
        // Not `look`: as long as nobody was told that it failed, what did open is kept.
        let mut stage = self.lock();
        if matches!(*stage, Stage::Running(_)) {
            *stage = Stage::Done(result);
        }
        drop(stage);
        self.done.notify_all();
    }
}

/// Drops what was kept until the run returned.
struct Returned<'a>(&'a Mutex<Option<Guards>>);

impl Drop for Returned<'_> {
    fn drop(&mut self) {
        let guards = self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
        // Without the lock: what a guard does then is its own business.
        drop(guards);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc::{channel, Sender};
    use std::sync::LazyLock;

    use super::*;

    fn opening(limit: Duration) -> &'static Opening<u32> {
        Box::leak(Box::new(Opening::new("opening the GPU", limit)))
    }

    /// An opener that hangs until the sender is used, then succeeds with 7.
    fn hanging() -> (Sender<()>, impl FnOnce() -> Result<u32, String> + Send) {
        let (release, wait) = channel();
        (release, move || {
            let _ = wait.recv();
            Ok(7)
        })
    }

    #[test]
    fn both_limits_together_fit_the_hosts_30_seconds() {
        assert!(ADAPTER_LIMIT + DEVICE_LIMIT < Duration::from_secs(30));
    }

    #[test]
    fn it_runs_once_and_everyone_gets_its_result() {
        let o = opening(Duration::from_secs(60));
        assert_eq!(o.seen(), Stage::Idle);
        assert_eq!(o.result(|| Ok(1)), Ok(1));
        assert_eq!(o.result(|| Ok(2)), Ok(1));
        assert_eq!(o.seen(), Stage::Done(Ok(1)));
    }

    #[test]
    fn regression_a_panicking_run_is_an_error_for_good() {
        let o = opening(Duration::from_secs(60));
        let failed = Err("opening the GPU panicked: no driver".to_string());
        assert_eq!(o.result(|| panic!("no driver")), failed);
        assert_eq!(o.result(|| Ok(1)), failed);
        assert_eq!(o.seen(), Stage::Done(failed));
    }

    #[test]
    fn regression_a_hanging_run_fails_at_its_limit_and_a_late_finish_changes_nothing() {
        let o = opening(Duration::from_millis(50));
        let (release, open) = hanging();
        let (finished, done) = channel();
        let failed = o.result(move || {
            let result = open();
            let _ = finished.send(());
            result
        });
        assert_eq!(failed, Err("opening the GPU did not finish within its limit of 0 s; restart the app to use the GPU again".into()));
        release.send(()).unwrap();
        done.recv().unwrap();
        // The run may still be storing its result; give it the time to do so wrongly.
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(o.seen(), Stage::Done(failed.clone()));
        assert_eq!(o.result(|| Ok(1)), failed);
    }

    #[test]
    fn regression_a_guard_is_kept_until_a_run_given_up_on_returns() {
        // regression: at the limit nothing showed that the driver was still at work.
        struct Guard(Sender<()>);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = self.0.send(());
            }
        }
        let (dropped, gone) = channel();
        let guard = || Box::new(Guard(dropped.clone()));
        let o = opening(Duration::from_millis(50));
        assert!(o.keep_while_stuck(guard()).is_err(), "nothing runs");
        gone.recv().unwrap();

        let (release, open) = hanging();
        o.result(open).unwrap_err();
        assert!(o.keep_while_stuck(guard()).is_ok());
        assert!(gone.try_recv().is_err(), "the driver is still at work");
        release.send(()).unwrap();
        gone.recv_timeout(Duration::from_secs(60)).unwrap();
        assert!(o.keep_while_stuck(guard()).is_err(), "it returned");
    }

    #[test]
    fn regression_a_run_in_progress_is_seen_without_waiting_for_it() {
        let o = opening(Duration::from_secs(60));
        let (release, open) = hanging();
        let opener = std::thread::spawn(move || o.result(open));
        while o.seen() == Stage::Idle {
            std::thread::yield_now();
        }
        assert!(matches!(o.seen(), Stage::Running(_)));
        release.send(()).unwrap();
        assert_eq!(opener.join().unwrap(), Ok(7));
    }

    /// Time on [`moved_clock`] passes only here.
    static HOURS: AtomicU64 = AtomicU64::new(0);

    fn sleep_an_hour() {
        HOURS.fetch_add(1, Ordering::SeqCst);
    }

    fn moved_clock() -> Instant {
        static START: LazyLock<Instant> = LazyLock::new(Instant::now);
        *START + Duration::from_secs(3600 * HOURS.load(Ordering::SeqCst))
    }

    fn on_moved_clock(limit: Duration) -> &'static Opening<u32> {
        Box::leak(Box::new(Opening { clock: moved_clock, ..Opening::new("opening the GPU", limit) }))
    }

    /// Nobody waits for the run (its caller's thread died, say). Time is then added only when
    /// a probe looks, two seconds a look at most, so it takes several looks to fail.
    #[test]
    fn a_run_past_its_limit_is_seen_as_failed_with_nobody_waiting() {
        let o = on_moved_clock(Duration::from_secs(3));
        *o.lock() = Stage::Running(Waited::new(LOOK_EVERY, moved_clock()));
        sleep_an_hour();
        assert!(matches!(o.seen(), Stage::Running(_)), "one look counts two seconds of the hour");
        sleep_an_hour();
        assert!(matches!(o.seen(), Stage::Done(Err(_))));
    }

    #[test]
    fn regression_a_laptop_that_sleeps_while_the_gpu_opens_keeps_it() {
        let o = on_moved_clock(Duration::from_secs(60));
        let opened = o.result(|| {
            sleep_an_hour();
            assert!(matches!(o.seen(), Stage::Running(_)), "an hour asleep is not an hour of waiting");
            Ok(7)
        });
        assert_eq!(opened, Ok(7));
        assert_eq!(o.seen(), Stage::Done(Ok(7)));
    }

    /// The limit passed, but the first to look is the run itself, with a device that opened.
    #[test]
    fn regression_a_late_result_is_kept_unless_a_caller_was_told_it_failed() {
        for told in [false, true] {
            let o = on_moved_clock(Duration::from_secs(1));
            *o.lock() = Stage::Running(Waited::new(LOOK_EVERY, moved_clock()));
            sleep_an_hour();
            if told {
                assert!(matches!(o.seen(), Stage::Done(Err(_))));
            }
            o.finish(|| Ok(7));
            assert_eq!(o.seen() == Stage::Done(Ok(7)), !told, "told: {told}");
        }
    }
}
