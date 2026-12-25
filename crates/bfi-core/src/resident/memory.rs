//! Current and peak GPU memory, from CubeCL's allocator.
//!
//! CubeCL keeps one memory pool per calling thread and no peak, and asking from a new
//! thread would create a pool for it. So the pools are sampled on the threads that use
//! the GPU (after every [`Gpu::checked`] step, and after each readback inside a busy
//! scope) and any thread may read the ledger.

use std::collections::HashMap;
use std::thread::{current, ThreadId};

use super::Gpu;

/// GPU memory held through CubeCL. Staging buffers, uniforms and what the driver itself
/// allocates are not included.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMemory {
    /// Bytes live tensors use.
    pub in_use_bytes: u64,
    /// Bytes reserved on the device (in use, padding and pooled for reuse).
    pub reserved_bytes: u64,
    /// The highest `reserved_bytes` sampled since the `Gpu` opened or
    /// [`Gpu::reset_peak_memory`]. A spike that came and went between samples is missed.
    pub peak_reserved_bytes: u64,
}

#[derive(Clone, Copy, Default)]
struct Pool {
    in_use: u64,
    reserved: u64,
}

#[derive(Default)]
pub(super) struct MemoryLedger {
    pools: HashMap<ThreadId, Pool>,
    peak: u64,
}

impl MemoryLedger {
    fn record(&mut self, thread: ThreadId, in_use: u64, reserved: u64) {
        self.pools.insert(thread, Pool { in_use, reserved });
        self.peak = self.peak.max(self.sum().reserved);
    }

    fn knows(&self, thread: ThreadId) -> bool {
        self.pools.contains_key(&thread)
    }

    fn sum(&self) -> Pool {
        self.pools.values().fold(Pool::default(), |a, p| Pool {
            in_use: a.in_use + p.in_use,
            reserved: a.reserved + p.reserved,
        })
    }

    fn reset_peak(&mut self) {
        self.peak = self.sum().reserved;
    }

    /// `None` until a pool was sampled.
    fn read(&self) -> Option<GpuMemory> {
        let now = self.sum();
        (!self.pools.is_empty()).then_some(GpuMemory {
            in_use_bytes: now.in_use,
            reserved_bytes: now.reserved,
            peak_reserved_bytes: self.peak,
        })
    }
}

impl Gpu {
    /// Current and peak GPU memory of the threads that used this `Gpu`. Fresh for the
    /// calling thread, last sampled for the others. `None` before anything was loaded
    /// through [`Gpu::checked`]. Engines that share a thread share its pool.
    pub fn memory(&self) -> Option<GpuMemory> {
        if self.memory.lock().knows(current().id()) {
            self.sample_memory();
        }
        self.memory.lock().read()
    }

    /// Restart the peak from what is reserved now, to measure one request.
    pub fn reset_peak_memory(&self) {
        self.memory.lock().reset_peak();
    }

    /// Record the calling thread's pool. A failed query leaves the last sample.
    pub(super) fn sample_memory(&self) {
        if let Ok(u) = self.client.memory_usage() {
            self.memory.lock().record(current().id(), u.bytes_in_use, u.bytes_reserved);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn other_thread() -> ThreadId {
        std::thread::spawn(|| current().id()).join().unwrap()
    }

    #[test]
    fn nothing_sampled_is_none_not_zero() {
        assert_eq!(MemoryLedger::default().read(), None);
    }

    #[test]
    fn pools_of_every_thread_add_up_and_the_peak_outlives_them() {
        let mut ledger = MemoryLedger::default();
        let (loader, decoder) = (current().id(), other_thread());
        ledger.record(loader, 700, 1000);
        ledger.record(decoder, 50, 200);
        ledger.record(decoder, 10, 100);
        let m = ledger.read().unwrap();
        assert_eq!((m.in_use_bytes, m.reserved_bytes, m.peak_reserved_bytes), (710, 1100, 1200));
        assert!(ledger.knows(loader) && !ledger.knows(other_thread()));
    }

    #[test]
    fn a_reset_peak_restarts_from_the_current_reservation() {
        let mut ledger = MemoryLedger::default();
        ledger.record(current().id(), 1, 900);
        ledger.record(current().id(), 1, 300);
        ledger.reset_peak();
        assert_eq!(ledger.read().unwrap().peak_reserved_bytes, 300);
        ledger.record(current().id(), 1, 400);
        assert_eq!(ledger.read().unwrap().peak_reserved_bytes, 400);
    }
}
