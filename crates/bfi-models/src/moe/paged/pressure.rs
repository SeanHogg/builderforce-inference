//! The memory that experts share with other programs. What was free when the model was loaded is
//! not theirs for good: a thread looks about once a second, also while nobody asks for an expert,
//! and gives back what others need. When that comes free again, the experts may have it.

use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::Context;
use bfi_core::return_freed_memory;

use super::reader::Shared;

/// How often the memory is looked at. Not measured.
const LOOK_EVERY: Duration = Duration::from_secs(1);

/// The memory that the experts of a model may take. A number alone is a size that somebody
/// stated: it stays what it is.
#[derive(Clone)]
pub struct ExpertBudget {
    pub(super) bytes: u64,
    /// Of a budget that others may cut.
    pub(super) shared: Option<Sharing>,
}

/// By what the experts give memory back.
#[derive(Clone)]
pub(super) struct Sharing {
    keep_free: u64,
    available: Arc<dyn Fn() -> Option<u64> + Send + Sync>,
    every: Duration,
}

impl From<u64> for ExpertBudget {
    fn from(bytes: u64) -> Self {
        Self { bytes, shared: None }
    }
}

impl ExpertBudget {
    /// At most `bytes`, and less while fewer than `keep_free` bytes would be `available`, which is
    /// asked again and again on a thread of its own; `None` from it changes nothing. Without a
    /// `keep_free`, a stated size.
    pub fn new(bytes: u64, keep_free: Option<u64>, available: impl Fn() -> Option<u64> + Send + Sync + 'static) -> Self {
        let shared = keep_free.map(|keep_free| Sharing { keep_free, available: Arc::new(available), every: LOOK_EVERY });
        Self { bytes, shared }
    }

    /// The same, looked at this often.
    #[cfg(test)]
    pub(crate) fn looking_every(mut self, every: Duration) -> Self {
        if let Some(shared) = &mut self.shared {
            shared.every = every;
        }
        self
    }
}

/// What experts that hold `held` bytes may take of the `planned` ones, so that `keep_free` stay
/// free. It goes by what there is now and by nothing before it.
fn may_take(planned: u64, held: u64, available: u64, keep_free: u64) -> u64 {
    held.saturating_add(available).saturating_sub(keep_free).min(planned)
}

/// The budget after one of `now` bytes. It falls at once to what the experts may take. It rises to
/// what they hold and half of what is free beside that: another model that looks at the same moment
/// sees the same free memory, and if each took all of it both would have to give it back. As the
/// experts take their half, the next look halves the rest.
fn next_budget(planned: u64, now: u64, held: u64, available: u64, keep_free: u64) -> u64 {
    let may = may_take(planned, held, available, keep_free);
    if may <= now {
        return may;
    }
    let half = available.saturating_sub(keep_free).div_ceil(2);
    held.saturating_add(half).clamp(now, may)
}

impl Sharing {
    fn look(&self, experts: &Shared) {
        let stats = &experts.stats;
        let planned = experts.cache_bytes + experts.buffers;
        let left = planned - stats.left_to_others();
        // What is available before what is held: an expert that comes in between counts twice until
        // the next look, where the other order would drop one for nothing.
        let ask = || (self.available)().map(|available| (available, stats.now()));
        let Some((mut available, mut now)) = ask() else { return };
        if may_take(planned, now.held_bytes, available, self.keep_free) < left {
            // Experts that went since the last look may be memory that the allocator still has: that
            // is given back before any other expert goes for it.
            return_freed_memory();
            let Some(again) = ask() else { return };
            (available, now) = again;
        }
        stats.leave_to_others(planned - next_budget(planned, left, now.held_bytes, available, self.keep_free));
        stats.saw_room(may_take(planned, now.held_bytes, available, self.keep_free) > now.budget_bytes);
        experts.keep_to_budget();
    }
}

/// The thread that looks. Dropping this ends it at once, wherever it is between two looks.
pub(super) struct Watcher {
    /// Nothing is ever sent: the thread ends when this is gone.
    stop: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Watcher {
    pub(super) fn start(experts: Arc<Shared>, sharing: Sharing) -> anyhow::Result<Self> {
        let (stop, stopped) = channel::<()>();
        let watch = move || {
            while stopped.recv_timeout(sharing.every) == Err(RecvTimeoutError::Timeout) {
                sharing.look(&experts);
            }
        };
        let thread = std::thread::Builder::new().name("bfi-expert-memory".into());
        let thread = thread.spawn(watch).context("starting the thread that gives the experts' memory back")?;
        Ok(Self { stop: Some(stop), thread: Some(thread) })
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        drop(self.stop.take());
        if let Some(thread) = self.thread.take() {
            // A panic of its own ended the looking, and nothing else.
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::next_budget;

    const PLANNED: u64 = 100;
    const KEEP_FREE: u64 = 10;

    #[test]
    fn experts_take_what_was_planned_unless_others_need_it() {
        for (what, now, held, available, budget) in [
            ("a quiet machine", 100, 100, 10, 100),
            ("more free than planned for", 100, 100, 50, 100),
            ("others took 7", 100, 100, 3, 93),
            ("those 7 were given back", 93, 93, 10, 93),
            ("others left again: a half first", 93, 93, 17, 97),
            ("others left more", 93, 93, 24, 100),
            ("a cache that is not full yet", 100, 20, 90, 100),
            ("a cache that is not full yet, and others took 30", 100, 20, 60, 70),
            ("a half of what is free beside what is held", 60, 30, 80, 65),
            ("a budget over that half, with room for it", 60, 44, 36, 60),
            ("nothing is left", 100, 5, 0, 0),
            ("more than there can be", 40, 40, u64::MAX, 100),
        ] {
            assert_eq!(next_budget(PLANNED, now, held, available, KEEP_FREE), budget, "{what}");
        }
    }

    #[test]
    fn a_budget_that_fell_is_whole_again_in_the_end() {
        // Others left just what the experts gave them.
        let (mut budget, mut held) = (13, 13);
        for _ in 0..8 {
            budget = next_budget(PLANNED, budget, held, PLANNED + KEEP_FREE - held, KEEP_FREE);
            held = budget;
        }
        assert_eq!(budget, PLANNED);
    }

    #[test]
    fn two_models_that_look_at_the_same_moment_settle_in_the_memory_they_share() {
        /// What one expert takes, what both models may hold together, and what stays free.
        const EXPERT: u64 = 4;
        const SHARED: u64 = 120;
        const FREE: u64 = 100;
        for start in [[100, 100], [100, 40], [40, 40], [0, 0]] {
            // As fast as an expert, or a hundred, is read between two looks.
            for reads in [1, 100] {
                let (mut held, mut budget) = (start, [PLANNED; 2]);
                let mut looks = Vec::new();
                for _ in 0..60 {
                    let available = SHARED + FREE - held[0] - held[1];
                    for (held, budget) in held.iter_mut().zip(&mut budget) {
                        *budget = next_budget(PLANNED, *budget, *held, available, FREE);
                        *held = (*budget / EXPERT * EXPERT).min(*held + reads * EXPERT);
                    }
                    looks.push(held);
                }
                let settled = held[0] + held[1];
                assert!(looks[40..].iter().all(|look| *look == held), "{start:?}, {reads} at once: {looks:?}");
                assert!(settled <= SHARED && settled + 2 * EXPERT > SHARED, "{start:?}, {reads} at once: {held:?}");
            }
        }
    }
}
