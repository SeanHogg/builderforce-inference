//! What goes back to the system when memory is short. A reader that is refused memory for an expert
//! tries again when some may have come free, and gives up only when none can. And experts over a
//! budget that fell go without waiting for the next to be asked for.

use std::sync::PoisonError;

use bfi_core::{NoMemory, Tensor};
use bfi_gguf::TensorReader;

use super::{Buffer, Job, Shared, State, LOOK_AGAIN};

/// The part of the experts in memory that goes when the system refuses memory for another: more
/// than the one needs, so that a pass has some for its own rows. Not measured.
const GIVEN_BACK_SHARE: u64 = 16;

/// How often memory may have come free, by where from.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Freed {
    /// A job ended, or experts or idle buffers were dropped.
    pub(super) given_back: u64,
    /// A refused reader stepped aside: its buffer is free for those still reading. It is
    /// nothing to wait for, or readers that step aside would wake each other for ever.
    stepped_aside: u64,
}

impl Shared {
    /// [`Self::read`], again each time the system refuses memory for it and some may have come
    /// free since. The refusal is the answer when none can.
    pub(super) fn read_making_room(&self, file: &mut TensorReader, buffer: &mut Buffer, job: &mut Job) -> anyhow::Result<Tensor> {
        loop {
            let before = self.lock().freed;
            let refused = match self.read(file, buffer, job) {
                Err(e) if NoMemory::caused(&e) => e,
                got => return got,
            };
            // Before it steps aside or gives up: the others read with what it had.
            *buffer = Buffer::default();
            if !self.find_memory(job.key.0, before) {
                return Err(refused);
            }
        }
    }

    /// Memory for one more read of an expert of `layer`, after one that was refused and began at
    /// `before`: what came free since; or else the buffers that no job has; or else what the experts
    /// take that nobody uses; or else what others give back when a job of theirs ends, or when a
    /// caller has freed the experts it dropped. False when this reader is the only one left, every
    /// expert is in use and nothing is about to be freed.
    ///
    /// The buffers go before the experts: the next job makes them again, and an expert that goes
    /// takes its part of the budget with it. Those that step aside wait for a job to end, so fewer
    /// and fewer read, down to one. Its job ends, either way, and that wakes the others.
    fn find_memory(&self, layer: usize, before: Freed) -> bool {
        let mut state = self.lock();
        if state.freed != before {
            return true;
        }
        if state.idle_buffers.free() {
            state.freed.given_back += 1;
            return true;
        }
        if self.do_with_less(&mut state, layer) {
            return true;
        }
        if state.reading == 1 && state.freeing == 0 {
            return false;
        }
        state.reading -= 1;
        state.freed.stepped_aside += 1;
        let given_back = state.freed.given_back;
        while state.freed.given_back == given_back && !state.closed {
            state = self.arrived.wait_timeout(state, LOOK_AGAIN).unwrap_or_else(PoisonError::into_inner).0;
        }
        state.reading += 1;
        !state.closed
    }

    /// Drop experts that nobody uses, a [`GIVEN_BACK_SHARE`]th of what is in memory or at least as
    /// much as one of `layer` takes, and keep the cache as small as that leaves it, or as small as
    /// it can be. False when every expert is in use.
    fn do_with_less(&self, state: &mut State, layer: usize) -> bool {
        let one = self.layers[layer].as_ref().map_or(0, |layer| layer.placed);
        let share = state.cache.used() / GIVEN_BACK_SHARE;
        let freed = self.free_idle(state, one.max(share));
        if freed {
            self.stats.refused(self.cache_bytes.saturating_sub(state.cache.used()));
        }
        freed
    }

    /// Free experts of `bytes` or a little more that nobody uses. False when there are none.
    fn free_idle(&self, state: &mut State, bytes: u64) -> bool {
        let freed = state.cache.drop_idle(bytes);
        // Back to the system, before anybody is told that there is more.
        drop(state.cache.take_evicted());
        if freed > 0 {
            state.freed.given_back += 1;
            self.show_held(state);
        }
        freed > 0
    }

    /// Free what the experts take over their budget as it is now, as far as nobody uses them. A
    /// [`GIVEN_BACK_SHARE`]th at a time, so that callers wait for the lock no longer than when a
    /// reader is refused. Once the budget is the least there is, the buffers that no job has go too;
    /// before that they would be counted as held and as available both.
    pub(in crate::moe::paged) fn keep_to_budget(&self) {
        loop {
            let mut state = self.lock();
            if state.closed {
                return;
            }
            if self.stats.given_up() == self.stats.spare_bytes() && state.idle_buffers.free() {
                state.freed.given_back += 1;
            }
            let used = state.cache.used();
            let over = used.saturating_sub(self.cache_bytes_now());
            let share = (used / GIVEN_BACK_SHARE).max(1);
            if !self.free_idle(&mut state, over.min(share)) {
                return;
            }
            drop(state);
            // There is room for a caller that waits for some.
            self.arrived.notify_all();
        }
    }
}
