//! The memory there is for a model with experts, and what of it one may take.

/// Memory left free of what is available, for what other programs take later, but never more
/// than half of it: a small model fits in a small machine. Not measured.
pub(super) const RESERVE_BYTES: u64 = 2 << 30;

/// Says what is available for as long as a model is loaded, on whichever thread asks.
#[cfg(not(test))]
pub(crate) fn available_later() -> impl Fn() -> Option<u64> + Send + Sync + 'static {
    bfi_core::available_memory_bytes
}

/// The machine of a test is that of the thread which loads.
#[cfg(test)]
pub(crate) fn available_later() -> impl Fn() -> Option<u64> + Send + Sync + 'static {
    let available = super::choice::tests::AVAILABLE.with(std::sync::Arc::clone);
    move || Some(available.load(std::sync::atomic::Ordering::SeqCst))
}

/// The memory there is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// All of it.
    pub total: u64,
    /// The share of it for models, where the system does not say what is available.
    pub budget: u64,
    /// What nobody uses; `None` where the system does not say.
    pub available: Option<u64>,
}

impl Limits {
    /// Asked anew each time: a model that was just dropped has left its memory.
    pub fn now() -> Self {
        #[cfg(test)]
        if let Some(given) = super::choice::tests::GIVEN.get() {
            return given;
        }
        Self {
            total: bfi_core::total_memory_bytes(),
            budget: bfi_core::memory_budget_bytes(),
            available: bfi_core::available_memory_bytes(),
        }
    }

    /// The memory a model should stay in: what is available, less the reserve. Where the system
    /// does not say, half the budget: other programs may have the rest.
    pub(super) fn room(self) -> u64 {
        match (self.available, self.reserve()) {
            (Some(available), Some(reserve)) => available - reserve,
            _ => self.budget / 2,
        }
    }

    /// What of the available memory is left to other programs.
    pub(super) fn reserve(self) -> Option<u64> {
        self.available.map(|available| RESERVE_BYTES.min(available / 2))
    }

    /// The memory a load may take before it is refused.
    fn most(self) -> u64 {
        self.available.unwrap_or(self.budget)
    }

    /// The most a load may take once a held model that takes `held` bytes is gone.
    pub(super) fn without(self, held: u64) -> u64 {
        self.available.map_or(self.budget, |available| available.saturating_add(held).min(self.total))
    }
}

/// What one model may take of [`Limits`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Allowed {
    /// [`Limits::room`].
    pub(super) room: u64,
    /// [`Limits::most`].
    pub(super) most: u64,
}

impl From<Limits> for Allowed {
    fn from(limits: Limits) -> Self {
        Self { room: limits.room(), most: limits.most() }
    }
}

impl Allowed {
    /// No more than `cap`, if there is one.
    pub(super) fn within(self, cap: Option<u64>) -> Self {
        let cap = cap.unwrap_or(u64::MAX);
        Self { room: self.room.min(cap), most: self.most.min(cap) }
    }
}
