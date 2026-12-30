//! An error the device raised, read from the typed `wgpu::Error`: out of memory, which may
//! pass, or anything else, which is about what was asked for.

use super::ResidentError;

pub(super) struct Raised {
    out_of_memory: bool,
    why: String,
}

impl From<wgpu::Error> for Raised {
    fn from(e: wgpu::Error) -> Self {
        Self { out_of_memory: matches!(e, wgpu::Error::OutOfMemory { .. }), why: e.to_string() }
    }
}

/// An error known only by its text is never called out of memory.
impl From<&str> for Raised {
    fn from(why: &str) -> Self {
        Self { out_of_memory: false, why: why.into() }
    }
}

impl Raised {
    /// What it means to the caller that was doing `what`.
    pub(super) fn during(self, what: &str) -> ResidentError {
        let why = format!("{what}: {}", self.why);
        if self.out_of_memory {
            ResidentError::OutOfMemory(why)
        } else {
            ResidentError::Allocation(why)
        }
    }
}

/// Steps that run out of memory on purpose.
#[cfg(all(feature = "test-hooks", not(target_family = "wasm")))]
pub(super) mod starved {
    use std::sync::{Arc, Mutex, PoisonError};

    use super::Raised;
    use crate::resident::Gpu;

    /// The step's name, and how many of it still succeed.
    #[derive(Clone, Default)]
    pub(in crate::resident) struct Starved(Arc<Mutex<Option<(&'static str, usize)>>>);

    impl Starved {
        /// The error for this run of `step`, if it is to fail.
        pub(in crate::resident) fn next(&self, step: &str) -> Option<Raised> {
            let mut starved = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let (_, left) = starved.as_mut().filter(|(name, _)| *name == step)?;
            if *left == 0 {
                return Some(wgpu::Error::OutOfMemory { source: "a test's allocation".into() }.into());
            }
            *left -= 1;
            None
        }
    }

    impl Gpu {
        /// Every [`Gpu::checked`] or [`Gpu::read_step`] step called `step` runs out of memory after its first
        /// `succeed` runs, until `None` ends it. For the whole process's device. Returns the
        /// setting it replaces, with the runs that were still to succeed.
        pub fn run_out_of_memory(&self, starve: Option<(&'static str, usize)>) -> Option<(&'static str, usize)> {
            std::mem::replace(&mut *self.health.starved.0.lock().unwrap_or_else(PoisonError::into_inner), starve)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::{block_on, native_limits, open_native};

    #[test]
    fn regression_only_wgpus_out_of_memory_is_out_of_memory() {
        // regression: both were `Allocation`, so a host could not tell a full GPU, worth
        // another try later, from a file the GPU cannot hold.
        let full = Raised::from(wgpu::Error::OutOfMemory { source: "heap".into() }).during("upload");
        assert!(matches!(full, ResidentError::OutOfMemory(_)), "{full}");
        // The text does not decide.
        let description = "Out of Memory".to_string();
        let invalid = Raised::from(wgpu::Error::Validation { source: "size".into(), description }).during("upload");
        assert!(matches!(invalid, ResidentError::Allocation(_)), "{invalid}");
        assert!(matches!(Raised::from("Out of Memory").during("upload"), ResidentError::Allocation(_)));
    }

    #[test]
    fn a_buffer_over_the_devices_limit_is_refused_and_not_out_of_memory() {
        let Some(gpu) = crate::gpu_or_skip(open_native(), "the buffer limit test") else { return };
        let over = native_limits().unwrap().max_buffer_bytes + 8;
        let refused = block_on(gpu.probe_kv(over, 1)).unwrap_err();
        assert!(matches!(refused, ResidentError::Allocation(_)), "{refused}");
        assert!(block_on(gpu.probe_kv(1024, 2)).is_ok());
    }
}
