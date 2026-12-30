//! What one request took of the GPU: how long it was busy, and the most memory reserved.

use std::sync::Arc;
use std::time::Duration;

use bfi_core::resident::{block_on, BusyScope};

use super::slot::Core;

/// Measures the requests of one [`super::ResidentModel`].
#[derive(Clone)]
pub struct Meter(Arc<Core>);

/// One request being measured. It must end on the thread that started it.
pub struct RequestMeter {
    core: Arc<Core>,
    busy: BusyScope,
}

impl Meter {
    pub(super) fn new(core: &Arc<Core>) -> Self {
        Self(Arc::clone(core))
    }

    /// Why the model's GPU was lost; `None` while it lives.
    pub fn lost(&self) -> Option<String> {
        self.0.with(|model| model.gpu().lost())
    }

    /// Start a request: the peak restarts from what is reserved now.
    pub fn start(&self) -> RequestMeter {
        let busy = self.0.with(|model| {
            model.gpu().reset_peak_memory();
            model.gpu().busy_scope()
        });
        RequestMeter { core: Arc::clone(&self.0), busy }
    }
}

impl RequestMeter {
    /// The GPU's busy time and the peak of its reserved bytes, each `None` when it was not
    /// measured ([`BusyScope::finish`]); both on a lost device.
    pub fn finish(self) -> (Option<Duration>, Option<u64>) {
        let Self { core, busy } = self;
        core.with(|model| {
            let busy = block_on(busy.finish());
            match model.gpu().lost() {
                Some(_) => (None, None),
                None => (busy, model.gpu().memory().map(|m| m.peak_reserved_bytes)),
            }
        })
    }
}
