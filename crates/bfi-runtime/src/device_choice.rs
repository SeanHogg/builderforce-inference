//! CPU or GPU, by a short measurement on this machine (`docs/design/gpu-by-default.md`,
//! sections 3 and 6). It knows no engine: a host loads the model on each device behind
//! [`Contenders`], and has already settled what needs no measurement (a device asked for by
//! name, no adapter, a format the GPU path lacks).

mod cache;
mod decision;
mod entry;
#[cfg(test)]
mod fakes;
mod key;
mod marker;
mod measure;
mod orphans;

use std::io::{self, ErrorKind};
use std::time::Duration;

use anyhow::{anyhow, Error, Result};

pub use cache::DeviceCache;
pub use decision::{decide, ChosenDevice, ProbeRates, Rates, Workload, GPU_MARGIN};
pub use entry::{Entry, Failed, Measured};
pub use key::{AdapterParts, DeviceKey, KeyParts, ModelParts};
pub use measure::{measure, Clock, Contender, SystemClock, CHUNK_TOKENS, PROBE_CONTEXT};

use marker::{Begin, Marker, CRASHED};

/// With more of the CPU than this in use by others, a result is not kept (estimated).
pub const MAX_OTHER_CPU_LOAD: f32 = 0.25;

/// The two devices of a probe. Each device is asked for at most once, the CPU first, and the
/// GPU only when the CPU is done. So where both copies of the weights do not fit, `gpu` can
/// release the CPU's first.
pub trait Contenders {
    /// The share of the CPU that other programs use now, 0 to 1; `None` when unknown. Asked
    /// before the CPU is measured and again after it, when neither device works.
    fn other_cpu_load(&mut self) -> Option<f32>;
    fn cpu(&mut self) -> Result<&mut dyn Contender>;
    /// The first call that may touch the GPU: the marker is there from before it until the
    /// GPU's measurement ends.
    fn gpu(&mut self) -> Result<&mut dyn Contender>;
}

/// Whether a GPU that failed with this error is worth keeping off for a day: its memory was
/// full, or its device was lost. Any other error is about this load alone, and is not kept.
pub type IsGpuFault = fn(&Error) -> bool;

/// The device to use, and why.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub device: ChosenDevice,
    /// For people: `probe: 1.4x faster than CPU`.
    pub reason: String,
    /// What this probe, or the one in the cache, measured.
    pub rates: Option<ProbeRates>,
    /// No probe ran for this answer; it is the cache's.
    pub from_cache: bool,
}

impl Outcome {
    fn cpu(reason: String) -> Self {
        Self { device: ChosenDevice::Cpu, reason, rates: None, from_cache: false }
    }

    fn failed_before(reason: &str) -> Self {
        Self { from_cache: true, ..Self::cpu(format!("GPU failed before: {reason}")) }
    }

    /// The marker is taken: by a call of this process that never returned, or by another bfi.
    fn held(cache: &DeviceCache) -> Self {
        Self::cpu(cache.stuck().unwrap_or_else(|| "another bfi is starting on the GPU".into()))
    }

    fn gave_up(error: &Error) -> Self {
        Self::cpu(format!("the GPU failed: {error:#}"))
    }

    fn not_marked(error: &Error) -> Self {
        Self::cpu(format!("GPU not tried, a crash could not be noted: {error:#}"))
    }

    fn measured(rates: ProbeRates, workload: Workload, from_cache: bool) -> Self {
        let (device, reason) = decide(&rates, workload);
        Self { device, reason, rates: Some(rates), from_cache }
    }

    /// The reason, and the speeds behind it where there are any.
    pub fn explained(&self) -> String {
        match &self.rates {
            Some(rates) => format!("{} ({rates})", self.reason),
            None => self.reason.clone(),
        }
    }
}

/// The device for `key`: what the cache knows, else a probe. A GPU that fails means the CPU
/// now, and for a day when it is a `fault`; a CPU that fails is an error.
///
/// After an answer from the cache the model is on no device yet. A host then loads it on the
/// GPU within [`on_gpu`].
pub fn choose(
    cache: &DeviceCache,
    key: &DeviceKey,
    workload: Workload,
    contenders: &mut dyn Contenders,
    clock: &dyn Clock,
    fault: IsGpuFault,
) -> Result<Outcome> {
    if let (Some(known), _) = look_up(cache, key, workload) {
        return Ok(known);
    }
    let _alone = match cache.lock_probe() {
        Ok(lock) => lock,
        Err(e) => return Ok(Outcome::cpu(not_measured(&e))),
    };
    // Whoever had the lock may have measured this very model.
    match look_up(cache, key, workload) {
        (Some(known), _) => return Ok(known),
        (None, Marker::Live) => return Ok(Outcome::held(cache)),
        _ => {}
    }

    let before = contenders.other_cpu_load();
    let cpu = measure(contenders.cpu()?, clock)?;
    let load = [before, contenders.other_cpu_load()].into_iter().flatten().reduce(f32::max);
    let gpu = match marked(cache, key, Duration::ZERO, fault, || contenders.gpu().and_then(|gpu| measure(gpu, clock))) {
        Ok(Ok(gpu)) => gpu,
        Ok(Err(e)) => return Ok(Outcome::gave_up(&e)),
        Err(refused) => return Ok(refused),
    };

    let others_were_busy = load.is_some_and(|load| load > MAX_OTHER_CPU_LOAD);
    let rates = ProbeRates { cpu, gpu };
    if !others_were_busy && cpu.usable() && gpu.usable() {
        report_unsaved(cache.record(key, rates, load));
    }
    Ok(Outcome::measured(rates, workload, false))
}

/// What [`choose`] would answer for `key` without a probe; `None` when it would measure.
pub fn known(cache: &DeviceCache, key: &DeviceKey, workload: Workload) -> Option<Outcome> {
    look_up(cache, key, workload).0
}

/// What needs no probe: a failure that still holds, or the measured speeds; and the marker.
fn look_up(cache: &DeviceCache, key: &DeviceKey, workload: Workload) -> (Option<Outcome>, Marker) {
    if let Some(why) = cache.stuck() {
        return (Some(Outcome::cpu(why)), Marker::None);
    }
    let marker = match cache.settle(key) {
        Ok(marker) => marker,
        Err(e) => return (Some(Outcome::not_marked(&e)), Marker::None),
    };
    let known = cache.get(key).and_then(|entry| match entry.failure() {
        Some(failed) => Some(Outcome::failed_before(&failed.reason)),
        None => entry.measured.as_ref().map(|measured| Outcome::measured(measured.rates, workload, true)),
    });
    (known, marker)
}

fn not_measured(error: &Error) -> String {
    match error.downcast_ref::<io::Error>().map(io::Error::kind) {
        Some(ErrorKind::TimedOut) => "not measured: another bfi is still measuring".into(),
        _ => format!("not measured: {error:#}"),
    }
}

/// `work`, which loads the model of `key` on the GPU after [`choose`] took it from the cache.
/// Another bfi that loads the same model is waited for. Where `work` cannot start, or fails,
/// the answer that is left: the CPU, and why.
pub fn on_gpu<T>(cache: &DeviceCache, key: &DeviceKey, fault: IsGpuFault, work: impl FnOnce() -> Result<T>) -> Result<T, Outcome> {
    marked(cache, key, cache.waits.load, fault, work)?.map_err(|e| Outcome::gave_up(&e))
}

/// `request`, which asks the driver for an adapter: a driver can crash on that too. After two
/// crashes in a row it is an error for a day, or until [`DeviceKey::adapter`] is forgotten.
pub fn on_adapter<T>(cache: &DeviceCache, request: impl FnOnce() -> Result<T>) -> Result<T> {
    let never: IsGpuFault = |_| false;
    marked(cache, &DeviceKey::adapter(), cache.waits.adapter, never, request).unwrap_or_else(|refused| Err(anyhow!(refused.reason)))
}

/// `work` under `key`'s marker until it ends, or why it did not begin. A `fault` is recorded.
fn marked<T>(
    cache: &DeviceCache,
    key: &DeviceKey,
    wait: Duration,
    fault: IsGpuFault,
    work: impl FnOnce() -> Result<T>,
) -> Result<Result<T>, Outcome> {
    // Also for another model: the driver that did not return is the same.
    if let Some(why) = cache.stuck() {
        return Err(Outcome::cpu(why));
    }
    let marker = match cache.begin_within(key, wait) {
        Ok(Begin::Started(marker)) => marker,
        Ok(Begin::Busy) => return Err(Outcome::held(cache)),
        Ok(Begin::Crashed) => return Err(Outcome::failed_before(CRASHED)),
        Err(e) => return Err(Outcome::not_marked(&e)),
    };
    // Also what the bfi that was waited for noted.
    if let Some(failed) = cache.get(key).as_ref().and_then(Entry::failure) {
        return Err(Outcome::failed_before(&failed.reason));
    }
    let done = work();
    if let Err(error) = &done {
        // Before the marker goes: a bfi that waits for it looks at the failures next.
        if fault(error) {
            report_unsaved(cache.mark_failed(key, &format!("{error:#}")));
        }
        cache.end_failed(marker, Outcome::gave_up(error).reason);
    }
    Ok(done)
}

/// The answer stands without the cache; the next load measures again.
pub fn report_unsaved(saved: Result<()>) {
    if let Err(e) = saved {
        eprintln!("bfi: the device measurement is not saved: {e:#}");
    }
}

#[cfg(test)]
mod tests;
