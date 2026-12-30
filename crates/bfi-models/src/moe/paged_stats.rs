//! What paged experts did so far, readable by anyone at any time: it takes no lock a request
//! holds, and keeps no expert in memory. The engine also says here how much of their memory it
//! needs for something else ([`ExpertStats::give_up`]).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::paged_times::{Clocks, ExpertTimes};

/// The counters of one loaded model.
#[derive(Debug, Default)]
pub struct ExpertStats {
    budget_bytes: u64,
    token_bytes: u64,
    /// What of the budget can be given up: the experts run in the rest.
    spare_bytes: u64,
    /// What of that is given up now.
    given_bytes: AtomicU64,
    /// What of that the system had no memory for. It stays given up: nothing says when there is
    /// more, and to fill the last of a machine's memory again would leave none for a pass.
    refused_bytes: AtomicU64,
    asked: AtomicU64,
    hits: AtomicU64,
    bytes_read: AtomicU64,
    held_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    clocks: Clocks,
}

/// [`ExpertStats`] at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertUse {
    /// What the experts in memory and the buffers they are read through may take now.
    pub budget_bytes: u64,
    /// Bytes one token reads when none of its experts is in memory.
    pub token_bytes: u64,
    /// Experts asked for. A layer asks once for an expert that several tokens of a batch use.
    pub asked: u64,
    /// Of those, the ones that needed no read of their own.
    pub hits: u64,
    pub bytes_read: u64,
    /// What experts and buffers take of the budget now.
    pub held_bytes: u64,
    /// The most they took.
    pub peak_bytes: u64,
    /// Where their time went.
    pub times: ExpertTimes,
}

impl ExpertStats {
    /// Nothing asked for yet.
    pub fn new(budget_bytes: u64, token_bytes: u64) -> Self {
        Self { budget_bytes, token_bytes, ..Self::default() }
    }

    /// Leave `bytes` of the budget to what else the model keeps, as far as the experts can do
    /// without; each call says all of it, so a smaller number gives the experts memory back. It
    /// holds from the next expert that is asked for.
    pub fn give_up(&self, bytes: u64) {
        self.given_bytes.store(bytes.min(self.spare_bytes), Relaxed);
    }

    /// The most [`Self::give_up`] can take.
    pub fn spare_bytes(&self) -> u64 {
        self.spare_bytes
    }

    /// What of the budget the experts do without: what was asked of them, or what the system
    /// refused them, whichever is more.
    pub(super) fn given_up(&self) -> u64 {
        self.given_bytes.load(Relaxed).max(self.refused_bytes.load(Relaxed))
    }

    pub fn now(&self) -> ExpertUse {
        ExpertUse {
            budget_bytes: self.budget_bytes - self.given_up(),
            token_bytes: self.token_bytes,
            asked: self.asked.load(Relaxed),
            hits: self.hits.load(Relaxed),
            bytes_read: self.bytes_read.load(Relaxed),
            held_bytes: self.held_bytes.load(Relaxed),
            peak_bytes: self.peak_bytes.load(Relaxed),
            times: self.clocks.now(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ExpertStats {
    /// These counters for experts that can do without `spare_bytes` of their budget.
    pub(super) fn with_spare(self, spare_bytes: u64) -> Self {
        Self { spare_bytes: spare_bytes.min(self.budget_bytes), ..self }
    }

    /// These counters for experts that `readers` threads read.
    pub(super) fn with_readers(self, readers: u64) -> Self {
        Self { clocks: Clocks::of(readers), ..self }
    }

    pub(super) fn clocks(&self) -> &Clocks {
        &self.clocks
    }

    /// The system has no memory for the last `bytes` of the budget: do without them, as far as the
    /// experts can.
    pub(super) fn refused(&self, bytes: u64) {
        self.refused_bytes.fetch_max(bytes.min(self.spare_bytes), Relaxed);
    }

    pub(super) fn count_asked(&self, asked: usize, hits: usize) {
        self.asked.fetch_add(asked as u64, Relaxed);
        self.hits.fetch_add(hits as u64, Relaxed);
    }

    pub(super) fn count_read(&self, bytes: u64) {
        self.bytes_read.fetch_add(bytes, Relaxed);
    }

    pub(super) fn set_held(&self, bytes: u64) {
        self.held_bytes.store(bytes, Relaxed);
        self.peak_bytes.fetch_max(bytes, Relaxed);
    }
}

impl ExpertUse {
    /// The share of the experts asked for that needed no read, 0 to 1; `None` before the first.
    pub fn hit_rate(&self) -> Option<f64> {
        (self.asked > 0).then(|| self.hits as f64 / self.asked as f64)
    }

    /// What was asked for and read after `before`; the sizes as they are now.
    pub fn since(&self, before: &Self) -> Self {
        Self {
            asked: self.asked.saturating_sub(before.asked),
            hits: self.hits.saturating_sub(before.hits),
            bytes_read: self.bytes_read.saturating_sub(before.bytes_read),
            times: self.times.since(&before.times),
            ..*self
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn experts_give_up_what_they_can_do_without_and_get_it_back() {
        let stats = ExpertStats::new(100, 10).with_spare(60);
        for (asked, budget) in [(20, 80), (u64::MAX, 40), (0, 100)] {
            stats.give_up(asked);
            assert_eq!((stats.now().budget_bytes, stats.given_up()), (budget, 100 - budget));
        }
        let fixed = ExpertStats::new(100, 10);
        fixed.give_up(1);
        assert_eq!(fixed.now().budget_bytes, 100);
    }

    #[test]
    fn what_the_system_refused_stays_given_up() {
        let stats = ExpertStats::new(100, 10).with_spare(60);
        stats.refused(30);
        stats.refused(20);
        for (asked, budget) in [(0, 70), (20, 70), (50, 50), (0, 70)] {
            stats.give_up(asked);
            assert_eq!(stats.now().budget_bytes, budget, "{asked} asked for beside it");
        }
        stats.refused(u64::MAX);
        assert_eq!(stats.now().budget_bytes, 40, "never below what the experts run in");
    }

    #[test]
    fn the_hit_rate_is_of_what_was_asked_for_since() {
        let stats = ExpertStats::new(100, 10);
        assert_eq!(stats.now().hit_rate(), None, "no rate before the first expert");
        stats.count_asked(4, 1);
        stats.count_read(30);
        let before = stats.now();
        assert_eq!(before.hit_rate(), Some(0.25));
        stats.count_asked(2, 2);
        stats.set_held(80);
        stats.set_held(60);
        let later = stats.now().since(&before);
        let want = ExpertUse { budget_bytes: 100, token_bytes: 10, asked: 2, hits: 2, bytes_read: 0, held_bytes: 60, peak_bytes: 80, times: ExpertTimes::default() };
        assert_eq!((later, later.hit_rate()), (want, Some(1.0)));
    }
}
