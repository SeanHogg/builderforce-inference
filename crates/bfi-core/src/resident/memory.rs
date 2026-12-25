//! Current and peak GPU memory, from CubeCL's allocator.
//!
//! CubeCL keeps no peak, and one memory pool per stream: a calling thread's id modulo
//! `streaming.max_streams` (128). A pool outlives the threads that used it and passes to a
//! later one, so the ledger is keyed by stream: it holds at most `max_streams` entries,
//! never counts a pool twice, and keeps an ended thread's entry because that memory is
//! still reserved. Asking from a new thread would create a pool for it, so the pools are
//! sampled on the threads that use the GPU (after every [`Gpu::checked`] step, and after
//! each readback inside a busy scope) and any thread may read the ledger.

use std::collections::HashMap;

use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl::stream_id::StreamId;

use super::Gpu;

/// GPU memory held through CubeCL. Staging buffers, uniforms and what the driver itself
/// allocates are not included.
///
/// Current for the calling thread. What other threads hold is as of their last
/// [`Gpu::checked`] step (or readback inside a busy scope): memory freed or reserved there
/// since, or left behind by a thread that ended, shows only once its pool is used again.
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

/// CubeCL's memory pool of one stream.
type PoolId = u64;

/// The calling thread's pool.
fn pool() -> PoolId {
    pool_of(StreamId::current(), CubeClRuntimeConfig::get().streaming.max_streams)
}

/// cubecl-runtime 0.10 `stream/base.rs` `stream_index`.
fn pool_of(stream: StreamId, max_streams: u8) -> PoolId {
    stream.value % u64::from(max_streams.max(1))
}

#[derive(Clone, Copy, Default)]
struct Pool {
    in_use: u64,
    reserved: u64,
}

#[derive(Default)]
pub(super) struct MemoryLedger {
    pools: HashMap<PoolId, Pool>,
    peak: u64,
}

impl MemoryLedger {
    fn record(&mut self, pool: PoolId, in_use: u64, reserved: u64) {
        self.pools.insert(pool, Pool { in_use, reserved });
        self.peak = self.peak.max(self.sum().reserved);
    }

    fn knows(&self, pool: PoolId) -> bool {
        self.pools.contains_key(&pool)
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
        if self.memory.lock().knows(pool()) {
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
        if let Ok(Ok(u)) = self.ask(|| self.client.memory_usage()) {
            self.memory.lock().record(pool(), u.bytes_in_use, u.bytes_reserved);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn other_thread() -> PoolId {
        std::thread::spawn(pool).join().unwrap()
    }

    #[test]
    fn nothing_sampled_is_none_not_zero() {
        assert_eq!(MemoryLedger::default().read(), None);
    }

    #[test]
    fn pools_of_every_thread_add_up_and_the_peak_outlives_them() {
        let mut ledger = MemoryLedger::default();
        let (loader, decoder) = (pool(), other_thread());
        ledger.record(loader, 700, 1000);
        ledger.record(decoder, 50, 200);
        ledger.record(decoder, 10, 100);
        let m = ledger.read().unwrap();
        assert_eq!((m.in_use_bytes, m.reserved_bytes, m.peak_reserved_bytes), (710, 1100, 1200));
        assert!(ledger.knows(loader) && !ledger.knows(other_thread()));
    }

    /// Threads come and go; CubeCL's pools do not. One entry per thread ever seen grew
    /// without bound and counted a pool again for every thread that inherited it.
    #[test]
    fn regression_a_pool_inherited_by_a_later_thread_is_counted_once() {
        let mut ledger = MemoryLedger::default();
        for thread in 0..1000 {
            ledger.record(pool_of(StreamId { value: thread }, 128), 1, 10);
        }
        assert_eq!(ledger.pools.len(), 128);
        assert_eq!(ledger.read().unwrap().reserved_bytes, 1280);
    }

    #[test]
    fn a_reset_peak_restarts_from_the_current_reservation() {
        let mut ledger = MemoryLedger::default();
        ledger.record(pool(), 1, 900);
        ledger.record(pool(), 1, 300);
        ledger.reset_peak();
        assert_eq!(ledger.read().unwrap().peak_reserved_bytes, 300);
        ledger.record(pool(), 1, 400);
        assert_eq!(ledger.read().unwrap().peak_reserved_bytes, 400);
    }
}
