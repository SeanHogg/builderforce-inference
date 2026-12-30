//! A model file onto the GPU: refused by its header where it can be, then uploaded tensor by
//! tensor, with the largest KV cache that fits. Whatever stops it is an error; another device
//! is never used instead.

use std::sync::Arc;

use anyhow::{ensure, Result};
use bfi_core::resident::{block_on, measurable_adapter, open_native, probe_native, AdapterIdentity, Gpu, NativeLimits};
use bfi_gguf::{GgufFile, ModelHeader, StreamedTensor};

use super::error::{coded, GpuFailure};
use super::ResidentModel;
use crate::gpu_codes::WEBGPU_UNAVAILABLE;
use crate::kv_cache::{gpu_kv_f16, requested_kv_dtype};
use crate::kv_plan::{kv_buffer_limit, served_context, CONTEXT_FLOOR, DEFAULT_KV_BUDGET_BYTES};
use crate::{KvRoom, LoraAdapter, Qwen3Resident, Qwen3ResidentLoader};

/// A GPU worth measuring a model on, and how the model's KV cache would be stored there.
#[derive(Debug, Clone)]
pub struct MeasurableGpu {
    pub adapter: AdapterIdentity,
    pub kv_f16: bool,
}

/// Whether this process's GPU can take the model of `header`, `adapter` merged in, as far as
/// that is known without opening the device. The driver is asked only for a model it could
/// run. Free GPU memory is not known: a load can still run out of it.
pub fn measurable_gpu(header: &ModelHeader, adapter: Option<Arc<LoraAdapter>>) -> Result<MeasurableGpu> {
    Qwen3ResidentLoader::check(header, adapter.clone())?;
    // A type that no GPU stores.
    gpu_kv_f16(requested_kv_dtype(), true)?;
    let (limits, gpu) = measurable_adapter().map_err(anyhow::Error::msg)?;
    let room = room_for(header, adapter.as_deref(), limits)?;
    let shape = crate::check_header(header)?;
    check_context(served_context(&shape, room.f16, room.budget_bytes, room.max_buffer_bytes), shape.trained_ctx)?;
    Ok(MeasurableGpu { adapter: gpu, kv_f16: room.f16 })
}

/// Load `file` on this process's GPU, `adapter` merged into the tensors it targets. The family
/// and every matrix's type are checked before the device is opened.
pub fn load_resident_model(file: &GgufFile, adapter: Option<Arc<LoraAdapter>>) -> Result<ResidentModel> {
    Qwen3ResidentLoader::check(file.header(), adapter.clone()).map_err(coded)?;
    let gpu = open_native().ok_or_else(|| unavailable(probe_native().err().unwrap_or_else(|| "the GPU did not open".into())))?;
    let limits = probe_native().map_err(unavailable)?;
    match place(file, adapter, &gpu, limits) {
        Ok(model) => Ok(ResidentModel::new(model)),
        Err(e) => {
            // What was placed is dropped by now.
            if gpu.lost().is_none() {
                gpu.release_unused();
            }
            Err(coded(e))
        }
    }
}

fn unavailable(message: String) -> GpuFailure {
    GpuFailure { code: WEBGPU_UNAVAILABLE, message }
}

/// The room for the KV cache, once every matrix is known to fit a buffer of the device.
fn room_for(header: &ModelHeader, adapter: Option<&LoraAdapter>, limits: NativeLimits) -> Result<KvRoom> {
    let room = KvRoom {
        f16: gpu_kv_f16(requested_kv_dtype(), limits.f16)?,
        budget_bytes: DEFAULT_KV_BUDGET_BYTES,
        max_buffer_bytes: kv_buffer_limit(Some(limits.max_binding_bytes), Some(limits.max_buffer_bytes)),
        max_binding_bytes: limits.max_binding_bytes,
    };
    if let Some(adapter) = adapter {
        adapter.check_merged_fits(header, Qwen3ResidentLoader::merged_type(), room.max_buffer_bytes)?;
    }
    Qwen3ResidentLoader::check_buffers(header, adapter, room.max_buffer_bytes)?;
    Ok(room)
}

fn place(file: &GgufFile, adapter: Option<Arc<LoraAdapter>>, gpu: &Gpu, limits: NativeLimits) -> Result<Qwen3Resident> {
    let header = file.header();
    let room = room_for(header, adapter.as_deref(), limits)?;
    let mut loader = Qwen3ResidentLoader::new_adapted(gpu.clone(), header, adapter)?;
    for info in &header.tensors {
        let bytes = file.with_tensor_bytes(&info.name, <[u8]>::to_vec)?;
        block_on(loader.accept_checked(vec![StreamedTensor { info: info.clone(), bytes }]))?;
    }
    let trained = loader.trained_ctx();
    let model = block_on(loader.finish_fitting(room))?;
    check_context(model.n_ctx(), trained)?;
    if model.n_ctx() < trained {
        eprintln!("bfi: the GPU serves a context of {} tokens; the model was trained for {trained}", model.n_ctx());
    }
    Ok(model)
}

/// A context under the smallest useful one is a model that does not fit.
fn check_context(served: usize, trained: usize) -> Result<()> {
    let least = CONTEXT_FLOOR.min(trained);
    ensure!(served >= least, "the model does not fit this GPU: it leaves room for {served} tokens of context, under the least of {least}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_context_under_the_floor_is_a_model_that_does_not_fit() {
        check_context(CONTEXT_FLOOR, 40_960).unwrap();
        check_context(32, 32).unwrap();
        let e = check_context(CONTEXT_FLOOR - 256, 40_960).unwrap_err().to_string();
        assert!(e.starts_with("the model does not fit this GPU") && e.contains("1792"), "{e}");
    }
}
