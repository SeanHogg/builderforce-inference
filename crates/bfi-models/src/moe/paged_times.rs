//! Where the time of paged experts goes: totals that only grow, so that two moments give what
//! happened between them. A part of an expert, one projection, is one job of a reader.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

/// The totals at one moment, in nanoseconds. Those of the readers are sums over all of them, so
/// they may grow faster than the clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertTimes {
    /// Callers stood still for experts that were not there yet, each on its own thread. While one
    /// computes with an expert and the next is on its way, it does not wait.
    pub waited_ns: u64,
    /// Jobs waited for a reader.
    pub queued_ns: u64,
    /// Readers read the file, or the system's copy of it in memory where reads go through that
    /// ([`bfi_gguf::TensorReader`]).
    pub read_ns: u64,
    /// Readers copied or converted what they read into the experts' own memory.
    pub placed_ns: u64,
    /// Jobs a reader took.
    pub jobs: u64,
    /// The readers there are, which is no total.
    pub readers: u64,
}

impl ExpertTimes {
    /// What came after `before`.
    pub(super) fn since(&self, before: &Self) -> Self {
        Self {
            waited_ns: self.waited_ns.saturating_sub(before.waited_ns),
            queued_ns: self.queued_ns.saturating_sub(before.queued_ns),
            read_ns: self.read_ns.saturating_sub(before.read_ns),
            placed_ns: self.placed_ns.saturating_sub(before.placed_ns),
            jobs: self.jobs.saturating_sub(before.jobs),
            readers: self.readers,
        }
    }
}

/// The totals of one loaded model, which its callers and readers add to.
#[derive(Debug, Default)]
pub(super) struct Clocks {
    readers: u64,
    waited: AtomicU64,
    queued: AtomicU64,
    read: AtomicU64,
    placed: AtomicU64,
    jobs: AtomicU64,
}

impl Clocks {
    pub(super) fn now(&self) -> ExpertTimes {
        ExpertTimes {
            waited_ns: self.waited.load(Relaxed),
            queued_ns: self.queued.load(Relaxed),
            read_ns: self.read.load(Relaxed),
            placed_ns: self.placed.load(Relaxed),
            jobs: self.jobs.load(Relaxed),
            readers: self.readers,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Clocks {
    pub(super) fn of(readers: u64) -> Self {
        Self { readers, ..Self::default() }
    }

    /// A caller stood still for `time` until an expert, or an error, came.
    pub(super) fn waited(&self, time: Duration) {
        add(&self.waited, time);
    }

    /// A reader took a job that was ordered `time` ago.
    pub(super) fn taken(&self, time: Duration) {
        self.jobs.fetch_add(1, Relaxed);
        add(&self.queued, time);
    }

    /// `run`, which reads the file.
    pub(super) fn reading<T>(&self, run: impl FnOnce() -> T) -> T {
        timed(&self.read, run)
    }

    /// `run`, which places what was read.
    pub(super) fn placing<T>(&self, run: impl FnOnce() -> T) -> T {
        timed(&self.placed, run)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn timed<T>(total: &AtomicU64, run: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let got = run();
    add(total, start.elapsed());
    got
}

#[cfg(not(target_arch = "wasm32"))]
fn add(total: &AtomicU64, time: Duration) {
    total.fetch_add(time.as_nanos() as u64, Relaxed);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn totals_grow_and_two_moments_give_what_was_between() {
        let clocks = Clocks::of(4);
        assert_eq!(clocks.now(), ExpertTimes { readers: 4, ..ExpertTimes::default() });
        clocks.waited(Duration::from_nanos(50));
        clocks.taken(Duration::from_nanos(7));
        let before = clocks.now();
        clocks.waited(Duration::from_nanos(30));
        clocks.taken(Duration::from_nanos(5));
        let nap = Duration::from_millis(2);
        clocks.reading(|| std::thread::sleep(nap));
        assert_eq!(clocks.placing(|| 3), 3);
        let between = clocks.now().since(&before);
        assert_eq!((between.waited_ns, between.queued_ns, between.jobs, between.readers), (30, 5, 1, 4));
        assert!(between.read_ns >= nap.as_nanos() as u64, "{between:?}");
        assert_eq!((clocks.now().waited_ns, clocks.now().jobs), (80, 2));
    }
}
