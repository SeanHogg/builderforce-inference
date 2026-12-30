//! `BFI_BACKEND=fastest`: the CPU or the GPU by [`crate::device_choice`], for a model that the
//! GPU path can run. Whatever speaks against the GPU is a reason for the CPU, never an error.

mod contenders;

use std::collections::BTreeSet;
use std::sync::{Arc, Once, OnceLock};

use anyhow::{ensure, Error, Result};
use bfi_core::resident::{keep_while_stuck, native_limits, AdapterIdentity, AdapterKind};
use bfi_gguf::{lookup_type, GgufFile, ModelHeader};
use bfi_models::gpu_codes::{GPU_OUT_OF_MEMORY, WEBGPU_UNAVAILABLE};
use bfi_models::kv_plan::{kv_bytes_per_token, CONTEXT_FLOOR};
use bfi_models::{GpuFailure, LoraAdapter, MeasurableGpu, Qwen3ResidentLoader};

use self::contenders::{Loads, TwoDevices};
use super::{check_undrafted, on_cpu, OnLoss, Placed, NO_HIDDEN_STATES};
use crate::device_choice::{
    self, choose, AdapterParts, ChosenDevice, DeviceCache, DeviceKey, KeyParts, ModelParts, SystemClock, Workload,
    PROBE_CONTEXT,
};
use crate::engine::EngineOptions;
use crate::tokenize::EmbedRefusal;

/// The user's cache. A marker stays while the driver is in a call that passed its time limit.
fn cache() -> &'static DeviceCache {
    static CACHE: OnceLock<DeviceCache> = OnceLock::new();
    CACHE.get_or_init(|| DeviceCache::home().kept_by(keep_while_stuck))
}

/// The model of `file` on the device that a measurement, now or before, found faster.
pub(super) fn place(file: &GgufFile, adapter: Option<Arc<LoraAdapter>>, options: &EngineOptions) -> Result<Placed> {
    let cache = cache();
    let measure_again = |key: &DeviceKey| {
        if let Err(e) = cache.forget_once(key) {
            eprintln!("bfi: the device is not measured again: {e:#}");
        }
    };
    if options.reprobe {
        measure_again(&DeviceKey::adapter());
    }
    let gpu = match screen(file.header(), adapter.clone(), options) {
        Ok(gpu) => gpu,
        Err(e) => return on_cpu(file, adapter.as_deref(), options, format!("{e:#}")),
    };
    let key = key(file.header(), adapter.as_deref(), &gpu);
    if options.reprobe {
        measure_again(&key);
    }

    let loads = Loads { file, adapter: adapter.as_ref(), device: gpu.adapter.backend };
    let mut two = TwoDevices::new(loads, gpu.adapter.kind == AdapterKind::Discrete);
    let outcome = choose(cache, &key, Workload::default(), &mut two, &SystemClock::default(), is_gpu_fault)?;
    let reason = outcome.explained();
    if outcome.device == ChosenDevice::Cpu {
        return match two.into_cpu() {
            Some(cpu) => Ok(because(cpu, reason)),
            None => on_cpu(file, adapter.as_deref(), options, reason),
        };
    }
    // No model is on the GPU yet when the answer is the cache's.
    let placed = two.into_gpu().map_or_else(|| device_choice::on_gpu(cache, &key, is_gpu_fault, || loads.gpu()), Ok);
    match placed {
        Ok(gpu) => {
            let mut placed = because(gpu, reason);
            placed.placement.on_loss = Some(marks_failed(cache, key));
            Ok(placed)
        }
        Err(cpu) => on_cpu(file, adapter.as_deref(), options, cpu.explained()),
    }
}

/// Whether [`place`] would put the model in a discrete GPU's own memory, by a measurement that is
/// known. One that is still to be made loads the model on the CPU first, so that model needs the
/// host's memory, whichever device wins. A GPU asked for by name is not asked about here: then
/// no model of this process is on the CPU, and none pages.
pub(crate) fn known_for_discrete_gpu(header: &ModelHeader, adapter: Option<Arc<LoraAdapter>>, options: &EngineOptions) -> bool {
    if options.reprobe || !bfi_core::fastest_from_env() {
        return false;
    }
    // Why it cannot run there is told by the load.
    let Ok(gpu) = screen(header, adapter.clone(), options) else { return false };
    let known = || device_choice::known(cache(), &key(header, adapter.as_deref(), &gpu), Workload::default());
    gpu.adapter.kind == AdapterKind::Discrete && known().is_some_and(|outcome| outcome.device == ChosenDevice::Gpu)
}

fn because(mut placed: Placed, reason: String) -> Placed {
    placed.placement.report.reason = Some(reason);
    placed
}

/// Whether the GPU's memory was full or its device was lost, which keeps a model off it for a
/// day. A device that did not open in time has the code of a lost one, but only a device that
/// opened can be lost.
fn is_gpu_fault(error: &Error) -> bool {
    let code = error.downcast_ref::<GpuFailure>().map(|failure| failure.code);
    // Asked after the attempt to open it, so this opens nothing.
    fault_of(code, || native_limits().is_some())
}

fn fault_of(code: Option<&str>, opened: impl FnOnce() -> bool) -> bool {
    match code {
        Some(GPU_OUT_OF_MEMORY) => true,
        Some(WEBGPU_UNAVAILABLE) => opened(),
        _ => false,
    }
}

/// Notes the first loss, so `key` stays off the GPU for a day.
fn marks_failed(cache: &'static DeviceCache, key: DeviceKey) -> OnLoss {
    let noted = Once::new();
    Box::new(move |why| {
        noted.call_once(|| device_choice::report_unsaved(cache.mark_failed(&key, &format!("the GPU was lost: {why}"))));
    })
}

/// The GPU to measure on, or why there is nothing to measure. What needs no driver comes first.
fn screen(header: &ModelHeader, adapter: Option<Arc<LoraAdapter>>, options: &EngineOptions) -> Result<MeasurableGpu> {
    check_undrafted(options, "the GPU")?;
    ensure!(!EmbedRefusal::concerns(header), "this file is for embedding, and {NO_HIDDEN_STATES}");
    let shape = bfi_models::check_header(header)?;
    let trained = shape.trained_ctx;
    ensure!(trained >= PROBE_CONTEXT, "a context of {trained} tokens is too short to measure ({PROBE_CONTEXT})");
    // Also `measurable_gpu`'s first check. Here a model the GPU cannot run needs no marker.
    Qwen3ResidentLoader::check(header, adapter.clone())?;
    let gpu = device_choice::on_adapter(cache(), || bfi_models::measurable_gpu(header, adapter.clone()))?;
    // Only a discrete GPU surely has memory of its own.
    if gpu.adapter.kind != AdapterKind::Discrete {
        let weights = bfi_models::weight_memory(header)? + merged_bytes(header, adapter.as_deref());
        let kv = kv_bytes_per_token(&shape, gpu.kv_f16) * CONTEXT_FLOOR.min(trained) as u64;
        check_shared_memory(weights.saturating_add(kv), bfi_core::memory_budget_bytes())?;
    }
    Ok(gpu)
}

/// What `adapter` adds to the weights on the GPU.
fn merged_bytes(header: &ModelHeader, adapter: Option<&LoraAdapter>) -> u64 {
    adapter.map_or(0, |a| a.extra_bytes_as(header, Qwen3ResidentLoader::merged_type().bytes_per_weight()))
}

/// On a GPU that shares the system's memory, a model larger than that swaps, or worse.
fn check_shared_memory(needed: u64, budget: u64) -> Result<()> {
    let mib = |bytes: u64| bytes.div_ceil(1 << 20);
    ensure!(
        needed <= budget,
        "the model does not fit the memory this GPU shares with the system: it needs {} MiB of {}",
        mib(needed),
        mib(budget)
    );
    Ok(())
}

fn key(header: &ModelHeader, adapter: Option<&LoraAdapter>, gpu: &MeasurableGpu) -> DeviceKey {
    let size = |field| header.arch_u64(field).unwrap_or(0) as usize;
    let widths = [
        size("embedding_length"),
        size("feed_forward_length"),
        size("attention.head_count"),
        size("attention.head_count_kv"),
        size("attention.key_length"),
        // The output matrix's rows: every decode step computes and reads back one number each.
        header.tensors.iter().find(|t| t.name == "token_embd.weight").and_then(|t| t.dims.last()).map_or(0, |&n| n as usize),
        merged_bytes(header, adapter) as usize,
    ];
    let matrices = header.tensors.iter().filter(|t| t.dims.len() > 1);
    let cpu_name = bfi_core::cpu_name().unwrap_or_default();
    let AdapterIdentity { name, kind, vendor_id, device_id, driver, driver_version, backend } = &gpu.adapter;
    DeviceKey::new(&KeyParts {
        adapter: AdapterParts {
            name,
            kind: kind.as_str(),
            vendor_id: *vendor_id,
            device_id: *device_id,
            driver,
            driver_version,
            backend,
        },
        model: ModelParts {
            architecture: header.architecture().unwrap_or_default(),
            layers: size("block_count"),
            widths: &widths,
            weight_formats: matrices.filter_map(|t| lookup_type(t.ggml_type)).map(|ty| ty.name).collect::<BTreeSet<_>>(),
        },
        kv_type: if gpu.kv_f16 { "f16" } else { "f32" },
        bfi_version: env!("CARGO_PKG_VERSION"),
        cpu_name: &cpu_name,
        threads: bfi_core::current_threads(),
    })
}

#[cfg(test)]
mod fault_tests {
    use anyhow::Context;
    use bfi_models::gpu_codes::GPU_BUFFER_LIMIT;

    use super::*;

    #[test]
    fn regression_only_a_full_or_a_lost_gpu_is_a_fault() {
        // regression: a device that took too long to open counted as a lost one, for good.
        for (code, opened, fault) in [
            (Some(GPU_OUT_OF_MEMORY), true, true),
            (Some(WEBGPU_UNAVAILABLE), true, true),
            (Some(WEBGPU_UNAVAILABLE), false, false),
            (Some(GPU_BUFFER_LIMIT), true, false),
            (None, true, false),
        ] {
            assert_eq!(fault_of(code, || opened), fault, "{code:?}, opened: {opened}");
        }
    }

    #[test]
    fn the_code_decides_and_not_the_text() {
        let full = GpuFailure { code: GPU_OUT_OF_MEMORY, message: "heap".into() };
        assert!(is_gpu_fault(&full.clone().into()));
        assert!(is_gpu_fault(&Err::<(), _>(full.clone()).context("load").unwrap_err()));
        assert!(!is_gpu_fault(&Error::msg(full.to_string())));
    }
}

#[cfg(test)]
mod tests;
