//! Work that several threads ask for and that must not run twice at once.

use anyhow::Result;
use std::sync::atomic::{fence, AtomicBool, Ordering};
use std::sync::{Mutex, TryLockError};

#[derive(Default)]
pub(super) struct OneAtATime {
    running: Mutex<()>,
    asked: AtomicBool,
}

impl OneAtATime {
    /// Do `work` and return the sum of what it gave. While another caller is doing it, this
    /// returns `None` at once, and that caller does it once more when it is through: what
    /// came up meanwhile is not left lying.
    pub(super) fn run(&self, mut work: impl FnMut() -> Result<usize>) -> Result<Option<usize>> {
        let mut done = None;
        self.asked.store(true, Ordering::SeqCst);
        // With the fence below: whoever finds the lock taken has its `asked` seen by the
        // holder after the holder let go.
        fence(Ordering::SeqCst);
        while self.asked.load(Ordering::SeqCst) {
            let running = match self.running.try_lock() {
                Ok(guard) => guard,
                // Work that panicked once may be tried again.
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => return Ok(done),
            };
            self.asked.store(false, Ordering::SeqCst);
            *done.get_or_insert(0) += work()?;
            drop(running);
            fence(Ordering::SeqCst);
        }
        Ok(done)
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
    }
}
