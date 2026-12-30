//! What the tests here share: a clock that moves only when a fake device works, and keys.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::time::Duration;

use anyhow::{bail, Result};

use super::cache::{DeviceCache, Waits};
use super::key::{AdapterParts, DeviceKey, KeyParts, ModelParts};
use super::measure::{Clock, Contender};

/// It gives up on another process at once, but for a change of the file.
pub fn cache_in(dir: &tempfile::TempDir) -> DeviceCache {
    let mut cache = DeviceCache::at(dir.path().join("device-choice.json"));
    cache.waits = Waits { probe: Duration::ZERO, load: Duration::ZERO, adapter: Duration::ZERO, ..Waits::default() };
    cache
}

pub fn key_parts(architecture: &str) -> KeyParts<'_> {
    KeyParts {
        adapter: AdapterParts {
            name: "AMD Radeon Graphics",
            kind: "integrated",
            vendor_id: 0x1002,
            device_id: 0x1681,
            driver: "AMD proprietary driver",
            driver_version: "25.10.2",
            backend: "vulkan",
        },
        model: ModelParts {
            architecture,
            layers: 36,
            widths: &[2560, 9728, 32, 8],
            weight_formats: BTreeSet::from(["Q8_0", "F16"]),
        },
        kv_type: "f16",
        bfi_version: "1.0.0",
        cpu_name: "A CPU",
        threads: 8,
    }
}

pub fn key(architecture: &str) -> DeviceKey {
    DeviceKey::new(&key_parts(architecture))
}

#[derive(Default)]
pub struct FakeClock(Cell<Duration>);

impl Clock for FakeClock {
    fn now(&self) -> Duration {
        self.0.get()
    }
}

pub struct FakeContender<'a> {
    clock: &'a FakeClock,
    chunk_ms: u64,
    step_ms: u64,
    pub warm_ups: usize,
    pub chunks: usize,
    pub steps: usize,
    /// The error of every decode step.
    pub fails: Option<&'static str>,
}

impl<'a> FakeContender<'a> {
    pub fn new(clock: &'a FakeClock, chunk_ms: u64, step_ms: u64) -> Self {
        Self { clock, chunk_ms, step_ms, warm_ups: 0, chunks: 0, steps: 0, fails: None }
    }

    fn work(&self, ms: u64) {
        self.clock.0.set(self.clock.0.get() + Duration::from_millis(ms));
    }
}

impl Contender for FakeContender<'_> {
    fn warm_up(&mut self) -> Result<()> {
        self.warm_ups += 1;
        self.work(10_000);
        Ok(())
    }

    fn prefill(&mut self, _tokens: usize) -> Result<()> {
        self.chunks += 1;
        self.work(self.chunk_ms);
        Ok(())
    }

    fn decode_step(&mut self) -> Result<()> {
        if let Some(error) = self.fails {
            bail!(error);
        }
        self.steps += 1;
        self.work(self.step_ms);
        Ok(())
    }
}
