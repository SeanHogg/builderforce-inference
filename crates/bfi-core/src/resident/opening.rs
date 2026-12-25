//! Something a driver does once per process and may never finish: requesting an adapter,
//! opening the device.
//!
//! It runs on a thread of its own, so a panic or a hang in the driver is that thread's.
//! Callers wait for it at most until its limit; past that it has failed for good, and a
//! result that still arrives is dropped. [`Opening::seen`] never waits.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::panic_message;

/// Where a run stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Stage<T> {
    Idle,
    Running(Instant),
    Done(Result<T, String>),
}

pub(super) struct Opening<T> {
    /// Names the run in its errors.
    what: &'static str,
    limit: Duration,
    stage: Mutex<Stage<T>>,
    done: Condvar,
}

impl<T: Clone + Send + 'static> Opening<T> {
    pub(super) const fn new(what: &'static str, limit: Duration) -> Self {
        Self { what, limit, stage: Mutex::new(Stage::Idle), done: Condvar::new() }
    }

    /// The stage, a run past its limit turned into the failure it is.
    fn stage(&self) -> MutexGuard<'_, Stage<T>> {
        let mut stage = self.stage.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*stage, Stage::Running(since) if since.elapsed() >= self.limit) {
            *stage = Stage::Done(Err(format!("{} did not finish within {} s", self.what, self.limit.as_secs())));
        }
        stage
    }

    /// Where the run stands now, without waiting for it.
    pub(super) fn seen(&self) -> Stage<T> {
        self.stage().clone()
    }

    /// The run's result. The first caller starts it; everyone waits, up to its limit.
    pub(super) fn result(&'static self, run: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
        let mut stage = self.stage();
        if matches!(*stage, Stage::Idle) {
            *stage = Stage::Running(Instant::now());
            let started = std::thread::Builder::new().name("bfi-gpu-open".into()).spawn(move || self.finish(run));
            if let Err(e) = started {
                *stage = Stage::Done(Err(format!("{} could not start: {e}", self.what)));
            }
        }
        loop {
            let left = match &*stage {
                Stage::Done(result) => return result.clone(),
                Stage::Running(since) => self.limit.saturating_sub(since.elapsed()),
                Stage::Idle => unreachable!("started above, and never reset"),
            };
            drop(self.done.wait_timeout(stage, left).unwrap_or_else(PoisonError::into_inner));
            stage = self.stage();
        }
    }

    fn finish(&self, run: impl FnOnce() -> Result<T, String>) {
        let result = catch_unwind(AssertUnwindSafe(run))
            .unwrap_or_else(|panic| Err(format!("{} panicked: {}", self.what, panic_message(&*panic))));
        let mut stage = self.stage();
        if matches!(*stage, Stage::Running(_)) {
            *stage = Stage::Done(result);
        }
        drop(stage);
        self.done.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{channel, Sender};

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
        assert_eq!(failed, Err("opening the GPU did not finish within 0 s".into()));
        release.send(()).unwrap();
        done.recv().unwrap();
        // The run may still be storing its result; give it the time to do so wrongly.
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(o.seen(), Stage::Done(failed.clone()));
        assert_eq!(o.result(|| Ok(1)), failed);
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

    /// Nobody waits for the run (its caller's thread died, say): the limit still counts.
    #[test]
    fn a_run_past_its_limit_is_seen_as_failed_with_nobody_waiting() {
        let o = opening(Duration::ZERO);
        *o.stage.lock().unwrap() = Stage::Running(Instant::now());
        assert!(matches!(o.seen(), Stage::Done(Err(_))));
    }
}
