//! [`Lru`]: eviction candidates in age order, so the next one to evict is read, not
//! searched for.

use std::collections::BTreeSet;

#[cfg(test)]
thread_local! {
    /// Candidates [`Lru::oldest`] looked at on this thread, over all calls.
    pub(crate) static LOOKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `(last_used, id)` of every candidate, oldest first (ties by id). The store that owns
/// the entries keeps it in step: O(log n) per change.
#[derive(Default)]
pub(crate) struct Lru {
    by_age: BTreeSet<(u64, u64)>,
}

impl Lru {
    pub(crate) fn insert(&mut self, last_used: u64, id: u64) {
        self.by_age.insert((last_used, id));
    }

    pub(crate) fn remove(&mut self, last_used: u64, id: u64) {
        self.by_age.remove(&(last_used, id));
    }

    pub(crate) fn clear(&mut self) {
        self.by_age.clear();
    }

    /// The least recently used candidate except `protect`: (last_used, id). At most two
    /// candidates are looked at.
    pub(crate) fn oldest(&self, protect: Option<u64>) -> Option<(u64, u64)> {
        self.by_age.iter().copied().find(|&(_, id)| {
            #[cfg(test)]
            LOOKED.with(|c| c.set(c.get() + 1));
            Some(id) != protect
        })
    }
}
