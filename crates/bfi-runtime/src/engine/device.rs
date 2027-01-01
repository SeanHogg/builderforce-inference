//! Where a loaded model runs: the placement `BFI_BACKEND` decided (`fastest.rs`: by a
//! measurement), what of the engine it switches off, and what a generation took of the GPU.

#[cfg(not(target_arch = "wasm32"))]
mod by_memory;
#[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
mod fastest;

use std::sync::Arc;
#[cfg(not(all(feature = "webgpu", not(target_family = "wasm"))))]
use std::time::Duration;

use anyhow::{bail, Result};
use bfi_core::{Backend, CpuBackend, DeviceChoice};
use bfi_gguf::{GgufFile, ModelHeader};
#[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
use bfi_models::Meter;
use bfi_models::{LoraAdapter, Model, Snapshot};

#[cfg(not(target_arch = "wasm32"))]
use self::by_memory::host_by_memory;
use super::{Engine, EngineOptions};
use crate::expert_memory::{Conversation, Experts};
use crate::tokenize::EmbedRefusal;

/// The device a loaded model runs on, why, and which features it runs with.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceReport {
    /// [`Engine::device`].
    pub device: String,
    /// The GPU's name, when the model runs on one of its own.
    pub adapter: Option<String>,
    /// Why this device; `None` when nothing but the default chose it.
    pub reason: Option<String>,
    /// `speculation`, `prefix_cache` and `embeddings`.
    pub features: Vec<FeatureState>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FeatureState {
    pub name: &'static str,
    pub on: bool,
    /// Whether the options, or the file itself, ask for it: only then is it worth a line in a
    /// log that it is off.
    pub asked: bool,
    /// Why it is off.
    pub reason: Option<String>,
}

/// What one generate call took of the GPU. `None`: not measured, as always on the CPU.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DeviceUsage {
    pub gpu_busy_ms: Option<f64>,
    /// The highest number of bytes reserved on the device, the model's included.
    pub gpu_peak_bytes: Option<u64>,
}

const SPECULATION: &str = "speculation";
const NO_BATCHED_VERIFY: &str = "this model's GPU state has no batched verify";
const NO_HIDDEN_STATES: &str = "a model on the GPU gives logits, not hidden states";

impl FeatureState {
    /// On when nothing speaks against it.
    fn unless(name: &'static str, asked: bool, off: Option<String>) -> Self {
        Self { name, on: off.is_none(), asked, reason: off }
    }
}

/// Told why the GPU was lost.
type OnLoss = Box<dyn Fn(&str) + Send + Sync>;

/// A loaded model's place, and the meter of the GPU it is on.
pub(super) struct Placement {
    report: DeviceReport,
    meter: Option<Meter>,
    last: DeviceUsage,
    measure_usage: bool,
    /// Only for a GPU that a measurement chose: the model can move to the CPU.
    on_loss: Option<OnLoss>,
    /// Where its experts are, if it has some.
    experts: Option<Experts>,
    /// For experts read from disk through a budget that `auto` chose.
    conversation: Option<Conversation>,
}

/// What [`place`] loaded.
pub(super) struct Placed {
    pub(super) model: Box<dyn Model>,
    /// What the merged adapter targets take over the file's packed tensors.
    pub(super) extra_bytes: u64,
    pub(super) placement: Placement,
    /// For a draft model; `None` when the model is GPU-resident, which takes none.
    pub(super) backend: Option<Arc<dyn Backend>>,
}

/// Load the model of `file` on `device`. What was asked for and cannot run there is an error;
/// a measured choice then is the CPU.
pub(super) fn place(
    file: &GgufFile,
    device: DeviceChoice,
    adapter: Option<Arc<LoraAdapter>>,
    options: &EngineOptions,
) -> Result<Placed> {
    let mut placed = match device {
        DeviceChoice::Host(backend) => host_by_memory(file, Arc::from(backend), adapter.as_deref(), options)?,
        DeviceChoice::Resident(kind) => {
            check_undrafted(options, kind.as_str())?;
            resident(file, kind.as_str(), adapter)?
        }
        DeviceChoice::Fastest => fastest(file, adapter, options)?,
    };
    placed.placement.report.features = features(placed.model.as_ref(), file.header(), options);
    Ok(placed)
}

fn host(file: &GgufFile, backend: Arc<dyn Backend>, adapter: Option<&LoraAdapter>) -> Result<Placed> {
    Ok(Placed {
        model: bfi_models::load_model_with(file, Arc::clone(&backend), adapter)?,
        // Merged adapter targets are held as f32 instead of packed.
        extra_bytes: adapter.map_or(0, |a| a.extra_bytes(file.header())),
        placement: Placement::host(backend.name()),
        backend: Some(backend),
    })
}

/// A browser has no file to read experts from.
#[cfg(target_arch = "wasm32")]
fn host_by_memory(file: &GgufFile, backend: Arc<dyn Backend>, adapter: Option<&LoraAdapter>, _options: &EngineOptions) -> Result<Placed> {
    host(file, backend, adapter)
}

#[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
use fastest::place as fastest;
#[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
pub(crate) use fastest::known_for_discrete_gpu;

/// This build has no GPU engine.
#[cfg(all(not(feature = "webgpu"), not(target_family = "wasm")))]
pub(crate) fn known_for_discrete_gpu(_header: &ModelHeader, _adapter: Option<Arc<LoraAdapter>>, _options: &EngineOptions) -> bool {
    false
}

#[cfg(not(all(feature = "webgpu", not(target_family = "wasm"))))]
fn fastest(file: &GgufFile, adapter: Option<Arc<LoraAdapter>>, options: &EngineOptions) -> Result<Placed> {
    on_cpu(file, adapter.as_deref(), options, "this build has no GPU engine".into())
}

/// The CPU that a measured choice ends on, and why.
fn on_cpu(file: &GgufFile, adapter: Option<&LoraAdapter>, options: &EngineOptions, reason: String) -> Result<Placed> {
    let mut placed = host_by_memory(file, Arc::new(CpuBackend), adapter, options)?;
    placed.placement.report.reason = Some(reason);
    Ok(placed)
}

/// Refuses speculation asked for on the GPU `device`.
fn check_undrafted(options: &EngineOptions, device: &str) -> Result<()> {
    if options.spec_lookup.is_some() || options.spec_draft.is_some() {
        bail!("speculative decoding cannot run on {device}: {NO_BATCHED_VERIFY}");
    }
    Ok(())
}

#[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
fn resident(file: &GgufFile, device: &str, adapter: Option<Arc<LoraAdapter>>) -> Result<Placed> {
    let merged = bfi_models::Qwen3ResidentLoader::merged_type().bytes_per_weight();
    let extra_bytes = adapter.as_ref().map_or(0, |a| a.extra_bytes_as(file.header(), merged));
    let model = bfi_models::load_resident_model(file, adapter)?;
    let report = DeviceReport {
        device: device.into(),
        adapter: bfi_core::resident::native_adapter().ok().map(|a| a.name),
        reason: Some("asked for by BFI_BACKEND".into()),
        features: Vec::new(),
    };
    let meter = Some(model.meter());
    let placement = Placement { report, meter, last: DeviceUsage::default(), measure_usage: true, on_loss: None, experts: None, conversation: None };
    Ok(Placed { model: Box::new(model), extra_bytes, placement, backend: None })
}

/// `bfi-core` can have the path without this crate's feature: another crate of the build asked.
#[cfg(not(all(feature = "webgpu", not(target_family = "wasm"))))]
fn resident(_file: &GgufFile, device: &str, _adapter: Option<Arc<LoraAdapter>>) -> Result<Placed> {
    bail!("BFI_BACKEND={device}: this build has no GPU engine")
}

fn features(model: &dyn Model, header: &ModelHeader, options: &EngineOptions) -> Vec<FeatureState> {
    let drafted = options.spec_lookup.is_some() || options.spec_draft.as_ref().is_some_and(|d| d.draft_len > 0);
    let uncached = (options.prefix_cache_bytes == 0).then(|| "its budget is 0 bytes".into());
    let unembedded = if model.embeds() {
        EmbedRefusal::of(header).map(|refusal| refusal.to_string())
    } else if model.state_caps().snapshot == Snapshot::Device {
        Some(NO_HIDDEN_STATES.into())
    } else {
        Some(format!("architecture '{}' has no embedding pass", model.architecture()))
    };
    vec![
        speculation(model, drafted),
        FeatureState::unless("prefix_cache", options.prefix_cache_bytes > 0, uncached),
        FeatureState::unless("embeddings", EmbedRefusal::concerns(header), unembedded),
    ]
}

fn speculation(model: &dyn Model, drafted: bool) -> FeatureState {
    let off = match (model.batched_verify(), drafted) {
        (false, _) => Some(NO_BATCHED_VERIFY),
        (true, false) => Some("not asked for"),
        (true, true) => None,
    };
    FeatureState::unless(SPECULATION, drafted, off.map(str::to_string))
}

impl Placement {
    /// On the host-tensor backend called `name`.
    pub(super) fn host(name: &str) -> Self {
        let report = DeviceReport { device: name.into(), adapter: None, reason: None, features: Vec::new() };
        Self { report, meter: None, last: DeviceUsage::default(), measure_usage: true, on_loss: None, experts: None, conversation: None }
    }
}

impl Engine {
    /// The name of the backend the model was loaded on and runs on (`"cpu"`, `"vulkan"`, …).
    pub fn device(&self) -> &str {
        &self.placement.report.device
    }

    /// The device, why, and what runs there.
    pub fn device_report(&self) -> &DeviceReport {
        &self.placement.report
    }

    /// Where the experts of a mixture-of-experts model are; `None` for any other.
    pub fn experts(&self) -> Option<&Experts> {
        self.placement.experts.as_ref()
    }

    /// Before a pass of `pass` tokens that leaves `kept` in all running sequences together:
    /// experts read from disk make room for what these and the prefix cache take beyond the
    /// plan, and take back what is free.
    pub(super) fn leave_room(&self, kept: usize, pass: usize) {
        if let Some(conversation) = &self.placement.conversation {
            conversation.takes(kept, pass, self.prefix_cache.used_bytes());
        }
    }

    /// Bytes of weights the loaded model holds: the GGUF's tensors as placed, plus what
    /// merged LoRA targets add by not being packed (the KV cache and prefix cache are extra).
    /// Of experts read from disk, those in memory now.
    pub fn weight_bytes(&self) -> u64 {
        self.experts().map_or(self.weight_bytes, |experts| experts.weights_held(self.weight_bytes))
    }

    /// Disable per-request GPU profiling when the caller consumes no device metrics.
    /// Device loss detection and backend selection remain active.
    pub fn set_device_metering(&mut self, enabled: bool) {
        self.placement.measure_usage = enabled;
    }

    /// What the last generate call took of the GPU, one that failed included.
    pub fn last_device_usage(&self) -> DeviceUsage {
        self.placement.last
    }

    /// Whether the model's weights and its sequence are in the GPU's memory, all of it taken at
    /// the load: a second model beside this one may find no room.
    pub fn is_on_gpu(&self) -> bool {
        self.placement.meter.is_some()
    }

    /// Whether a host that serves on should load this model again: the GPU that a measurement
    /// chose is lost, which is noted, so the next load is on the CPU. A GPU asked for by name
    /// stays the model's, and every request says that it is lost.
    pub fn outlived_its_gpu(&self) -> bool {
        let Placement { on_loss: Some(on_loss), meter: Some(meter), .. } = &self.placement else { return false };
        let lost = meter.lost();
        if let Some(why) = &lost {
            on_loss(why);
        }
        lost.is_some()
    }

    /// Refuses to turn speculation on where a verify gains nothing.
    pub(super) fn check_batched_verify(&self) -> Result<()> {
        if !self.model.batched_verify() {
            bail!("speculative decoding cannot run on {}: {NO_BATCHED_VERIFY}", self.device());
        }
        Ok(())
    }

    /// The report after speculation was turned on or off.
    pub(super) fn report_speculation(&mut self) {
        let now = speculation(self.model.as_ref(), self.proposer().is_some());
        if let Some(kept) = self.placement.report.features.iter_mut().find(|f| f.name == SPECULATION) {
            *kept = now;
        }
    }

    /// Run one generate call and keep what it took of the GPU; on the CPU, just run it.
    ///
    /// A busy scope is open for the whole call and no longer, which is what
    /// `Gpu::busy_scope` asks for: while one is open CubeCL's poll thread
    /// keeps a core busy, and a call computes on the GPU, not on that core.
    pub(super) fn measured<T>(&mut self, call: impl FnOnce(&mut Self) -> T) -> T {
        let request = self.placement.meter.as_ref().filter(|_| self.placement.measure_usage).map(Meter::start);
        let out = call(self);
        self.placement.last = request.map_or_else(DeviceUsage::default, |request| {
            let (busy, gpu_peak_bytes) = request.finish();
            DeviceUsage { gpu_busy_ms: busy.map(|t| t.as_secs_f64() * 1e3), gpu_peak_bytes }
        });
        // Noted now: a process that ends with this call asks no more.
        self.outlived_its_gpu();
        out
    }
}

/// A build without the GPU engine has nothing to measure: no value of these exists.
#[cfg(not(all(feature = "webgpu", not(target_family = "wasm"))))]
enum Meter {}
#[cfg(not(all(feature = "webgpu", not(target_family = "wasm"))))]
enum RequestMeter {}

#[cfg(not(all(feature = "webgpu", not(target_family = "wasm"))))]
impl Meter {
    fn start(&self) -> RequestMeter {
        match *self {}
    }

    fn lost(&self) -> Option<String> {
        match *self {}
    }
}

#[cfg(not(all(feature = "webgpu", not(target_family = "wasm"))))]
impl RequestMeter {
    fn finish(self) -> (Option<Duration>, Option<u64>) {
        match self {}
    }
}

/// The toy file that `bfi-engine` tests its engines on.
#[cfg(test)]
#[path = "../../../bfi-engine/tests/toy/mod.rs"]
mod toy;

#[cfg(test)]
#[path = "device_tests.rs"]
mod tests;
