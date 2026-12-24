//! Serving work on a worker thread while the main thread runs an event loop, in plain Rust
//! so the stop logic is tested on every platform. macOS's helper uses it with a CFRunLoop
//! turn as `turn` and `CFRunLoopStop` as `stop` (`mac/main_loop.rs`).
// Only the macOS helper serves this way; the tests run everywhere.
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Run `turn` until `done` is set. The flag is checked before every turn, so a worker that
/// finished before the loop started costs at most one bounded turn, never a hang.
pub(crate) fn run_until_done(done: &AtomicBool, mut turn: impl FnMut()) {
    while !done.load(Ordering::SeqCst) {
        turn();
    }
}

/// Mark the work finished and wake the loop.
pub(crate) fn finish(done: &AtomicBool, stop: impl Fn()) {
    done.store(true, Ordering::SeqCst);
    stop();
}

/// Calls [`finish`] when dropped — when the work returns and when it panics (on unwind).
struct Finished<S: Fn()> {
    done: Arc<AtomicBool>,
    stop: S,
}

impl<S: Fn()> Drop for Finished<S> {
    fn drop(&mut self) {
        finish(&self.done, &self.stop);
    }
}

/// How long to idle after a loop turn that returned before its time was up because it had
/// nothing to wait on (`finished_early`): the rest of the turn, so an empty event loop never
/// spins a core. `None` when the turn used its time or ended for a real event.
pub(crate) fn idle_after(finished_early: bool, turn: Duration, elapsed: Duration) -> Option<Duration> {
    (finished_early && elapsed < turn).then(|| turn - elapsed)
}

/// Run `work` on a worker thread while this thread runs `turn` until the work is done; `stop`
/// interrupts a turn in progress. A worker that cannot be started runs `work` here instead.
/// `Err` carries the worker's panic.
pub(crate) fn serve<W, T, S>(work: W, turn: T, stop: S) -> Result<(), Box<dyn Any + Send>>
where
    W: FnOnce() + Send + 'static,
    T: FnMut(),
    S: Fn() + Send + 'static,
{
    let done = Arc::new(AtomicBool::new(false));
    let guard = Finished { done: done.clone(), stop };
    // The work goes to the worker through a slot, so it is still here if the spawn fails.
    let slot = Arc::new(std::sync::Mutex::new(Some(work)));
    let theirs = slot.clone();
    let spawned = std::thread::Builder::new().name("bf-teach-stdio".into()).spawn(move || {
        let _guard = guard;
        let work = theirs.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(work) = work {
            work();
        }
    });
    match spawned {
        Ok(worker) => {
            run_until_done(&done, turn);
            worker.join()
        }
        Err(e) => {
            eprintln!("bf-teach: could not start the protocol thread ({e}); serving on the main thread instead");
            let work = slot.lock().unwrap_or_else(|p| p.into_inner()).take();
            if let Some(work) = work {
                work();
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn regression_a_flag_set_before_the_loop_starts_never_blocks() {
        let done = AtomicBool::new(true);
        let mut turns = 0;
        run_until_done(&done, || turns += 1);
        assert!(turns <= 1, "{turns} turns");
        let stopped = AtomicUsize::new(0);
        let done = AtomicBool::new(false);
        finish(&done, || {
            stopped.fetch_add(1, Ordering::SeqCst);
        });
        assert!(done.load(Ordering::SeqCst));
        assert_eq!(stopped.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn regression_serve_returns_when_the_work_does() {
        let stops = Arc::new(AtomicUsize::new(0));
        let s = stops.clone();
        let ran = Arc::new(AtomicBool::new(false));
        let r = ran.clone();
        let out = serve(
            move || r.store(true, Ordering::SeqCst),
            || std::thread::sleep(Duration::from_millis(5)),
            move || {
                s.fetch_add(1, Ordering::SeqCst);
            },
        );
        assert!(out.is_ok());
        assert!(ran.load(Ordering::SeqCst));
        assert_eq!(stops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn regression_a_panicking_worker_still_stops_the_loop_and_its_panic_is_returned() {
        let stops = Arc::new(AtomicUsize::new(0));
        let s = stops.clone();
        let out = serve(
            || panic!("protocol failed"),
            || std::thread::sleep(Duration::from_millis(5)),
            move || {
                s.fetch_add(1, Ordering::SeqCst);
            },
        );
        let panic = out.expect_err("the worker's panic is handed back");
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"protocol failed"));
        assert_eq!(stops.load(Ordering::SeqCst), 1, "the guard stopped the loop on unwind");
    }

    #[test]
    fn regression_an_empty_event_loop_idles_the_rest_of_its_turn() {
        let turn = Duration::from_millis(500);
        assert_eq!(idle_after(true, turn, Duration::from_millis(1)), Some(Duration::from_millis(499)));
        assert_eq!(idle_after(true, turn, turn), None);
        assert_eq!(idle_after(false, turn, Duration::from_millis(1)), None);
    }
}
