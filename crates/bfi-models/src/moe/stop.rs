//! Ending a pass whose experts are read from disk. Such a pass is long, because it is made of
//! many tokens so that each expert is read once, and it asks its store for experts in every
//! layer that has some: there it can be told to end.

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

/// Says whether the running pass is to end. It is asked before each expert runs.
pub type StopCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// A pass that a [`StopCheck`] ended. The sequence has the tokens it had before that pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the pass was stopped")]
pub struct PassStopped;

/// The check there is now, if any.
#[derive(Default)]
pub(super) struct Stop(Mutex<Option<StopCheck>>);

impl Stop {
    pub(super) fn set(&self, check: Option<StopCheck>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = check;
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn check(&self) -> Option<StopCheck> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

impl fmt::Debug for Stop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Stop")
    }
}
