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
    /// `available` can be relied on ([`bfi_core::AVAILABLE_MEMORY_IS_EXACT`]).
    pub exact: bool,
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
            exact: bfi_core::AVAILABLE_MEMORY_IS_EXACT,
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

    /// The memory of a model whose experts give theirs back when other programs need it, on a host
    /// that lets a model keep `cap`: the room, over `cap` too. Where the system does not say what
    /// is available, or says too much, nothing would tell the experts in time, and `cap` holds.
    pub fn paged_room(self, cap: u64) -> u64 {
        if self.exact && self.available.is_some() {
            self.room()
        } else {
            self.room().min(cap)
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
    /// With all of its experts in memory: [`Limits::room`], inside the host's limit.
    pub(super) room: u64,
    /// With its experts read from disk: [`Limits::paged_room`].
    pub(super) paged_room: u64,
    /// Before it is refused: [`Limits::most`], inside the host's limit.
    pub(super) most: u64,
}

impl Allowed {
    /// On a host that lets a model keep `cap`.
    pub(super) fn under(limits: Limits, cap: u64) -> Self {
        Self { room: limits.room().min(cap), paged_room: limits.paged_room(cap), most: limits.most().min(cap) }
    }
}

impl From<Limits> for Allowed {
    fn from(limits: Limits) -> Self {
        Self::under(limits, u64::MAX)
    }
}
