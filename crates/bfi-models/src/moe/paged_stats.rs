//! What paged experts did so far, readable by anyone at any time: it takes no lock a request
//! holds, and keeps no expert in memory. The engine also says here how much of their memory it
//! needs for something else ([`ExpertStats::give_up`]), and when a pass is to end
//! ([`ExpertStats::stop_when`]).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::paged_times::{Clocks, ExpertTimes};
use super::stop::{Stop, StopCheck};

/// The counters of one loaded model.
#[derive(Debug, Default)]
pub struct ExpertStats {
    budget_bytes: u64,
    token_bytes: u64,
    /// What of the budget can be given up: the experts run in the rest.
    spare_bytes: u64,
    /// What of that is given up now.
    given_bytes: AtomicU64,
    /// What of that the system had no memory for. It stays given up until [`Self::saw_room`] finds
    /// that there is more. Where nobody looks, that is for good: nothing says when there is, and to
    /// fill the last of a machine's memory again would leave none for a pass.
    refused_bytes: AtomicU64,
    /// How often something was refused while nothing was given up for it.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    refusals: AtomicU64,
    /// Looks in a row that found room since the last refusal.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    looks_with_room: AtomicU64,
    /// What of that other programs need now.
    others_bytes: AtomicU64,
    asked: AtomicU64,
    hits: AtomicU64,
    bytes_read: AtomicU64,
    held_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    clocks: Clocks,
    stop: Stop,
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
    /// without; each call says all of it, so a smaller number gives the experts memory back. The
    /// experts over it go when the next one is asked for, or at the next look at the machine's memory
    /// where there is one, whichever comes first.
    pub fn give_up(&self, bytes: u64) {
        self.given_bytes.store(bytes.min(self.spare_bytes), Relaxed);
    }

    /// The most [`Self::give_up`] can take.
    pub fn spare_bytes(&self) -> u64 {
        self.spare_bytes
    }

    /// End a pass with [`super::PassStopped`] once `check` says so, until this is called again.
    /// `None`: every pass runs to its end.
    pub fn stop_when(&self, check: Option<StopCheck>) {
        self.stop.set(check);
    }

    /// What of the budget the experts do without: what was asked of them, what the system refused
    /// them, or what other programs need, whichever is most. Each is seen in what is available, so
    /// their sum would count the same memory twice.
    pub(super) fn given_up(&self) -> u64 {
        [&self.given_bytes, &self.refused_bytes, &self.others_bytes].into_iter().fold(0, |most, bytes| most.max(bytes.load(Relaxed)))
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

    /// The check of [`Self::stop_when`].
    pub(super) fn stop_check(&self) -> Option<StopCheck> {
        self.stop.check()
    }

    /// The system has no memory for the last `bytes` of the budget: do without them, as far as the
    /// experts can.
    pub(super) fn refused(&self, bytes: u64) {
        let bytes = bytes.min(self.spare_bytes);
        if self.refused_bytes.fetch_max(bytes, Relaxed) == 0 && bytes > 0 {
            self.refusals.fetch_add(1, Relaxed);
        }
        self.looks_with_room.store(0, Relaxed);
    }

    /// Whether a look at the machine's memory found `room` for more than the budget is now: all of the
    /// room there is, and not the half of it by which a budget that others cut rises. What was
    /// refused may be had again after 2 such looks in a row, and after twice as many each time that
    /// it is refused again: a limit that the machine's figures do not show, such as one of this
    /// process alone, is then met ever more rarely.
    pub(super) fn saw_room(&self, room: bool) {
        if !room || self.refused_bytes.load(Relaxed) == 0 {
            self.looks_with_room.store(0, Relaxed);
            return;
        }
        let looks = self.looks_with_room.fetch_add(1, Relaxed) + 1;
        if looks >= 1u64 << self.refusals.load(Relaxed).min(32) {
            self.refused_bytes.store(0, Relaxed);
        }
    }

    /// What [`Self::leave_to_others`] left to them.
    pub(super) fn left_to_others(&self) -> u64 {
        self.others_bytes.load(Relaxed)
    }

    /// Other programs need `bytes` of the budget now: do without them, as far as the experts can.
    /// Each call says all of it, as with [`Self::give_up`].
    pub(super) fn leave_to_others(&self, bytes: u64) {
        self.others_bytes.store(bytes.min(self.spare_bytes), Relaxed);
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
    fn regression_what_was_refused_is_had_again_once_there_is_room() {
        // regression: a machine that was full for a moment left the experts less for good.
        let stats = ExpertStats::new(100, 10).with_spare(60);
        let looks = |rooms: &[bool]| {
            rooms.iter().for_each(|&room| stats.saw_room(room));
            stats.now().budget_bytes
        };
        // Two of one shortage.
        stats.refused(30);
        stats.refused(40);
        assert_eq!([looks(&[true]), looks(&[false, true]), looks(&[true])], [60, 60, 100], "two in a row");
        stats.refused(40);
        assert_eq!([looks(&[true; 3]), looks(&[true])], [60, 100], "refused again, four");
        looks(&[true; 100]);
        stats.refused(40);
        assert_eq!([looks(&[true; 7]), looks(&[true])], [60, 100], "and then eight, whatever was seen before");
        stats.refused(40);
        stats.leave_to_others(20);
        assert_eq!(looks(&[true; 16]), 80, "what others need is still theirs");
    }

    #[test]
    fn what_others_need_is_not_added_to_what_was_given_up_and_comes_back() {
        let stats = ExpertStats::new(100, 10).with_spare(60);
        stats.give_up(20);
        for (needed, budget) in [(10, 80), (30, 70), (u64::MAX, 40), (0, 80)] {
            stats.leave_to_others(needed);
            assert_eq!(stats.now().budget_bytes, budget, "{needed} needed by others");
        }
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
