//! Memory a sequence asked for and could not have, where the request goes on without it. The
//! host learns that, and why, from here.

use bfi_models::{SeqState, Snapshot};

use crate::PrefixCache;

/// Reasons kept until they are taken: the newest ones.
pub(crate) const MOST_REASONS: usize = 4;

impl PrefixCache {
    /// What had no memory since the last call, once: a [`Self::restore`], an insert, or what
    /// the caller noted.
    pub fn take_refusal(&mut self) -> Option<String> {
        let refused = std::mem::take(&mut self.refused);
        (!refused.is_empty()).then(|| refused.join("; "))
    }

    /// Keep `why` for [`Self::take_refusal`], unless it is there already.
    pub fn note_refusal(&mut self, why: String) {
        if self.refused.contains(&why) {
            return;
        }
        if self.refused.len() == MOST_REASONS {
            self.refused.remove(0);
        }
        self.refused.push(why);
    }

    /// `skipped` tokens of `state` are not cached, for want of a copy of `copied` of them: a
    /// refusal, unless the state cannot be copied out at all.
    pub(crate) fn refuse_copy(&mut self, state: &SeqState, skipped: usize, copied: usize) {
        if state.caps().snapshot != Snapshot::No {
            let first = if copied < skipped { "the first page of them, " } else { "" };
            let bytes = state.snapshot_bytes(copied);
            self.note_refusal(format!("{skipped} tokens could not be cached: no memory for {first}a copy of {bytes} bytes"));
        }
    }
}
