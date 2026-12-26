//! Memory the cache asked for and could not have. The request goes on without the cache;
//! this is where its host learns that, and why.

use bfi_models::{SeqState, Snapshot};

use crate::PrefixCache;

impl PrefixCache {
    /// What a [`Self::restore`] or an insert since the last call had no memory for, once.
    pub fn take_refusal(&mut self) -> Option<String> {
        self.refused.take()
    }

    pub(crate) fn refuse(&mut self, why: String) {
        self.refused = Some(match self.refused.take() {
            Some(earlier) => format!("{earlier}; {why}"),
            None => why,
        });
    }

    /// A copy of `n` tokens of `state` was not made. That is a refusal, unless the state
    /// cannot be copied out at all.
    pub(crate) fn refuse_copy(&mut self, state: &SeqState, n: usize) {
        if state.caps().snapshot != Snapshot::No {
            let bytes = state.snapshot_bytes(n);
            self.refuse(format!("{n} tokens could not be cached: no memory for a copy of {bytes} bytes"));
        }
    }
}
