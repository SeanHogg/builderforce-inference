//! Stopping a pull from outside it. One flag is shared between whoever may stop the pull
//! (a server whose client went away) and the download loop, which checks it before a file's
//! work, on every read of a body, between one file and the next, and before any part is
//! given its name. A stopped pull keeps what it downloaded as the partials the next pull
//! resumes, and never publishes a model.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};

use super::watch::Run;
use crate::StoreError;

/// A pull's cancellation. Cloning shares the one flag: `cancel` on any clone stops the
/// pull at its next checkpoint.
#[derive(Clone, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
    pub fn new() -> Self {
        Self::default()
    }

    /// Stop the pull at its next checkpoint.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

impl Run for Cancel {
    fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            bail!(StoreError::Cancelled("the pull was cancelled; pull again to resume it".into()));
        }
        Ok(())
    }
}
