//! How long something has been waited for, leaving out the time the machine slept.

use std::time::Duration;

use cubecl::profile::Instant;

/// Time waited, added up each time someone looks. The clock alone will not do: on Windows it
/// goes on while a laptop sleeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Waited {
    every: Duration,
    total: Duration,
    looked: Instant,
}

impl Waited {
    /// Nothing yet, at `now`. Whoever waits looks about once `every`.
    pub(super) fn new(every: Duration, now: Instant) -> Self {
        Self { every, total: Duration::ZERO, looked: now }
    }

    /// Time waited up to `now`. A gap since the last look counts for two intervals at most:
    /// a longer one means the machine slept, the host did not run us, or the look itself was
    /// held up (a shader compiling). None of them says that what is awaited is stuck.
    pub(super) fn look(&mut self, now: Instant) -> Duration {
        self.total += now.duration_since(self.looked).min(2 * self.every);
        self.looked = now;
        self.total
    }

    /// Time waited at the last look.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn total(&self) -> Duration {
        self.total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_gap_counts_as_two_intervals_at_most() {
        let every = Duration::from_secs(5);
        let mut at = Instant::now();
        let mut waited = Waited::new(every, at);
        for (gap, total) in [(5, 5), (8 * 3600, 15), (5, 20), (10, 30)] {
            at += Duration::from_secs(gap);
            assert_eq!(waited.look(at), Duration::from_secs(total), "after a gap of {gap} s");
        }
        assert_eq!(waited.total(), Duration::from_secs(30));
    }
}
