//! Work that several threads ask for and that must not run twice at once.

use anyhow::Result;
use std::sync::atomic::{fence, AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};

#[derive(Default)]
pub(super) struct OneAtATime {
    running: Mutex<()>,
    asked: AtomicBool,
}

impl OneAtATime {
    /// Do `work` and return the sum of what it gave. While another caller is doing it, this
    /// returns `None` at once, and that caller does it once more when it is through: what
    /// came up meanwhile is not left lying. Unless its work fails: then what was asked for
    /// meanwhile waits for the next call, after a change of a file or in the regular round.
    pub(super) fn run(&self, work: impl FnMut() -> Result<usize>) -> Result<Option<usize>> {
        self.take_turns(work, || match self.running.try_lock() {
            Ok(guard) => Some(guard),
            // Work that panicked once may be tried again.
            Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        })
    }

    /// Do `work` after whoever is doing it: what was there before this call is done when it
    /// returns, or the error is this caller's.
    pub(super) fn wait_and_run(&self, work: impl FnMut() -> Result<usize>) -> Result<usize> {
        let done = self.take_turns(work, || Some(self.running.lock().unwrap_or_else(PoisonError::into_inner)))?;
        Ok(done.unwrap_or(0))
    }

    fn take_turns<'a>(
        &'a self,
        mut work: impl FnMut() -> Result<usize>,
        turn: impl Fn() -> Option<MutexGuard<'a, ()>>,
    ) -> Result<Option<usize>> {
        let mut done = None;
        self.asked.store(true, Ordering::SeqCst);
        // With the fence below: whoever finds the lock taken has its `asked` seen by the
        // holder after the holder let go.
        fence(Ordering::SeqCst);
        loop {
            let Some(running) = turn() else { return Ok(done) };
            self.asked.store(false, Ordering::SeqCst);
            *done.get_or_insert(0) += work()?;
            drop(running);
            fence(Ordering::SeqCst);
            if !self.asked.load(Ordering::SeqCst) {
                return Ok(done);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn regression_work_asked_for_while_it_runs_is_done_once_more_and_not_beside_it() {
        // regression: two callers did the same work at once.
        let one = OneAtATime::default();
        let runs = Cell::new(0);
        let done = one.run(|| {
            runs.set(runs.get() + 1);
            if runs.get() == 1 {
                // The last moment: this run has looked for work already.
                assert_eq!(one.run(|| panic!("beside the first")).unwrap(), None);
            }
            Ok(10)
        });
        assert_eq!((done.unwrap(), runs.get()), (Some(20), 2));
        assert_eq!(one.run(|| Ok(1)).unwrap(), Some(1), "and nothing is left over");
    }

    #[test]
    fn work_that_failed_or_panicked_can_be_done_again() {
        let one = OneAtATime::default();
        assert!(one.run(|| anyhow::bail!("no")).is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| one.run(|| panic!("on purpose")))).is_err());
        assert_eq!(one.run(|| Ok(1)).unwrap(), Some(1));
        assert_eq!(one.wait_and_run(|| Ok(1)).unwrap(), 1);
    }

    #[test]
    fn a_caller_that_waits_does_the_work_itself_even_when_the_one_before_failed() {
        let one = OneAtATime::default();
        let (started, has_started) = std::sync::mpsc::channel();
        let (go, go_on) = std::sync::mpsc::channel::<()>();
        let (first, second) = std::thread::scope(|s| {
            let first = s.spawn(|| {
                let (started, go_on) = (started, go_on);
                one.run(|| {
                    started.send(())?;
                    go_on.recv()?;
                    anyhow::bail!("no")
                })
            });
            has_started.recv().unwrap();
            let second = s.spawn(|| one.wait_and_run(|| Ok(7)));
            go.send(()).unwrap();
            (first.join().unwrap(), second.join().unwrap())
        });
        assert!(first.is_err());
        assert_eq!(second.unwrap(), 7);
    }
}
