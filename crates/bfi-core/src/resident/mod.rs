//! GPU-resident tensors and ops on CubeCL's wgpu runtime (feature `webgpu`).
//!
//! Why a second path next to [`crate::Backend`]: `Backend` is synchronous and
//! host-tensor based (each GPU op reads its result back). Browsers cannot block
//! on a GPU readback, so the WebGPU engine keeps weights, activations and the KV
//! cache on the device, *enqueues* a whole forward pass, and awaits exactly one
//! readback (the logits) per step via [`Gpu::read_f32`].
//!
//! The same code runs natively (wgpu → Vulkan, Metal on macOS), which is how the
//! kernels are tested against [`crate::CpuBackend`] without a browser.
//!
//! Weights stay packed: one device buffer per tensor holding the GGUF block bytes.
//! Supported weight types are [`RESIDENT_WEIGHT_TYPES`]; anything else is a
//! [`ResidentError::UnsupportedType`] naming the tensor.

#[cfg(not(target_family = "wasm"))]
mod adapter;
mod busy;
mod device;
mod health;
#[cfg(not(target_family = "wasm"))]
mod lane;
mod limited;
mod memory;
#[cfg(not(target_family = "wasm"))]
mod opening;
mod ops;
mod raised;
#[cfg(test)]
mod tests;
#[cfg(not(target_family = "wasm"))]
mod turn;
mod wait;
mod waited;

use std::sync::Arc;

use bfi_gguf::{f32s_from_le, le_bytes_of, lookup_type, LeWord};
use cubecl::client::ComputeClient;
use cubecl::server::Handle;
use cubecl::wgpu::WgpuRuntime;
use parking_lot::Mutex;

#[cfg(not(target_family = "wasm"))]
pub use adapter::{AdapterIdentity, AdapterKind};
pub use busy::BusyScope;
#[cfg(target_family = "wasm")]
pub use device::{open_webgpu, FoundGpu};
#[cfg(not(target_family = "wasm"))]
pub use device::{
    keep_while_stuck, measurable_adapter, native_adapter, native_adapter_missing, native_backend, native_limits, open_native,
    probe_native, NativeLimits,
};
#[cfg(all(feature = "test-hooks", not(target_family = "wasm")))]
pub use device::{driver_asked, measure_software_adapters, panic_on_open};
#[cfg(not(target_family = "wasm"))]
pub use lane::Lane;
pub use limited::WithinOpenLimit;
pub use memory::GpuMemory;
pub use ops::RopeTable;
pub use crate::resident_types::{resident_supports, RESIDENT_WEIGHT_TYPES};
#[cfg(not(target_family = "wasm"))]
pub use wait::block_on;
pub use wait::RECHECK;

/// The runtime every resident tensor lives on.
pub type ResidentClient = ComputeClient<WgpuRuntime>;

/// Refuse a matrix of a type outside [`RESIDENT_WEIGHT_TYPES`], naming `tensor`: what
/// [`Gpu::upload_weight`] starts with, for a caller that has only the header.
pub fn check_weight_type(tensor: &str, ggml_type: u32) -> Result<(), ResidentError> {
    if resident_supports(ggml_type) {
        return Ok(());
    }
    Err(ResidentError::UnsupportedType {
        tensor: tensor.to_string(),
        id: ggml_type,
        type_name: lookup_type(ggml_type).map_or_else(|| "unknown".into(), |t| t.name.to_string()),
    })
}

/// Refuse a buffer of `bytes` for `tensor` on a device whose largest is `limit`: for a
/// caller that has only the header. Uploads are padded to whole words.
pub fn check_buffer_size(tensor: &str, bytes: u64, limit: u64) -> Result<(), ResidentError> {
    let bytes = bytes.next_multiple_of(4);
    if bytes <= limit {
        return Ok(());
    }
    Err(ResidentError::BufferLimit { tensor: tensor.to_string(), bytes, limit })
}

#[derive(Debug, thiserror::Error)]
pub enum ResidentError {
    #[error("tensor {tensor} has GGML type {type_name} (id {id}), which the WebGPU engine cannot run")]
    UnsupportedType {
        tensor: String,
        id: u32,
        type_name: String,
    },
    #[error("tensor {tensor} needs a {bytes}-byte GPU buffer, over this device's {limit}-byte limit")]
    BufferLimit { tensor: String, bytes: u64, limit: u64 },
    #[error("tensor {tensor}: {msg}")]
    BadShape { tensor: String, msg: String },
    #[error("GPU readback failed: {0}")]
    Readback(String),
    /// An allocation (upload, KV cache) found the GPU's memory full; the buffers it made
    /// are invalid. It may fit once other work gives memory back.
    #[error("the GPU ran out of memory: {0}")]
    OutOfMemory(String),
    /// An allocation hit any other device error (a buffer over the device's limit, a
    /// validation error); the buffers it made are invalid.
    #[error("GPU allocation failed: {0}")]
    Allocation(String),
    /// `device.lost` fired; nothing on this device works any more.
    #[error("the GPU device was lost ({0})")]
    DeviceLost(String),
}

/// An f32 (or u32) device buffer of `len` elements.
#[derive(Clone)]
pub struct DeviceTensor {
    pub(crate) handle: Handle,
    pub len: usize,
}

/// One layer's K or V cache, `[ctx, n_head_kv, head_dim]`, stored as f32 or as
/// packed f16 (two halves per `u32` word — half the memory, so twice the context).
#[derive(Clone)]
pub struct KvBuffer {
    pub(crate) words: DeviceTensor,
    /// Logical element count (`ctx · n_head_kv · head_dim`).
    pub elems: usize,
    pub f16: bool,
}

/// A packed weight matrix `[n_out, n_in]` (GGUF dims `[n_in, n_out]`).
#[derive(Clone)]
pub struct Weight {
    pub(crate) handle: Handle,
    pub(crate) words: usize,
    pub ggml_type: u32,
    pub n_out: u32,
    pub n_in: u32,
}

impl Weight {
    pub fn device_bytes(&self) -> usize {
        self.words * 4
    }
}

/// Device handle plus the op set a decoder needs.
#[derive(Clone)]
pub struct Gpu {
    client: ResidentClient,
    /// The raw wgpu device (kept from the setup on both paths): lets
    /// [`Gpu::kv_fits`] / [`Gpu::checked`] run allocations inside error scopes,
    /// which CubeCL does not expose (see `health.rs`).
    probe_device: wgpu::Device,
    /// Set by the device-lost callback.
    health: health::DeviceHealth,
    /// Every kernel launch passes here ([`Gpu::busy_scope`] times them).
    gate: Arc<busy::LaunchGate>,
    memory: Arc<Mutex<memory::MemoryLedger>>,
}

impl Gpu {
    fn new(
        client: ResidentClient,
        probe_device: wgpu::Device,
        health: health::DeviceHealth,
        epoch: busy::DeviceEpoch,
    ) -> Self {
        let gate = Arc::new(epoch.gate(&client));
        Self { client, probe_device, health, gate, memory: Arc::default() }
    }

    /// Uninitialised KV buffer of `elems` logical elements (`elems` even for f16).
    pub fn empty_kv(&self, elems: usize, f16: bool) -> KvBuffer {
        let words = if f16 { elems.div_ceil(2) } else { elems };
        KvBuffer {
            words: DeviceTensor {
                handle: self.client.empty(words.max(1) * 4),
                len: words,
            },
            elems,
            f16,
        }
    }

    /// The raw client, with every launch so far already enqueued on it.
    pub fn client(&self) -> &ResidentClient {
        self.gate.settle(self);
        &self.client
    }

    /// Upload one GGUF tensor's packed bytes as-is (padded to whole words).
    pub fn upload_weight(
        &self,
        tensor: &str,
        ggml_type: u32,
        dims: &[u64],
        bytes: &[u8],
    ) -> Result<Weight, ResidentError> {
        check_weight_type(tensor, ggml_type)?;
        let n_in = *dims.first().ok_or_else(|| ResidentError::BadShape {
            tensor: tensor.into(),
            msg: "no dims".into(),
        })?;
        let n_out: u64 = dims[1..].iter().product::<u64>().max(1);
        if n_in > u32::MAX as u64 || n_out > u32::MAX as u64 {
            return Err(ResidentError::BadShape {
                tensor: tensor.into(),
                msg: format!("dims {dims:?} exceed u32"),
            });
        }
        let ty = lookup_type(ggml_type).expect("resident types are registered");
        let want = ty.bytes_for_elems(n_in * n_out).ok_or_else(|| ResidentError::BadShape {
            tensor: tensor.into(),
            msg: format!("{n_in}x{n_out} is not a whole number of {} blocks", ty.name),
        })?;
        if want as usize != bytes.len() || n_in % ty.block_elems as u64 != 0 {
            return Err(ResidentError::BadShape {
                tensor: tensor.into(),
                msg: format!("{} bytes for {n_in}x{n_out} {}", bytes.len(), ty.name),
            });
        }
        let words = bytes.len().div_ceil(4);
        let handle = if bytes.len().is_multiple_of(4) {
            self.client.create_from_slice(bytes)
        } else {
            let mut padded = Vec::with_capacity(words * 4);
            padded.extend_from_slice(bytes);
            padded.resize(words * 4, 0);
            self.client.create_from_slice(&padded)
        };
        Ok(Weight {
            handle,
            words,
            ggml_type,
            n_out: n_out as u32,
            n_in: n_in as u32,
        })
    }

    pub fn upload_f32(&self, v: &[f32]) -> DeviceTensor {
        self.upload_words(v)
    }

    pub fn upload_u32(&self, v: &[u32]) -> DeviceTensor {
        self.upload_words(v)
    }

    /// One device buffer holding `v` little-endian, `v.len()` elements long.
    fn upload_words<T: LeWord>(&self, v: &[T]) -> DeviceTensor {
        DeviceTensor {
            handle: self.client.create_from_slice(&le_bytes_of(v)),
            len: v.len(),
        }
    }

    /// Uninitialised f32 buffer (callers write before they read).
    pub fn empty_f32(&self, len: usize) -> DeviceTensor {
        DeviceTensor {
            handle: self.client.empty(len.max(1) * 4),
            len,
        }
    }

    /// Await the buffer's contents. The only host sync point in a decode step.
    /// `Err(DeviceLost)` when the device is gone, or goes while this waits.
    pub async fn read_f32(&self, x: &DeviceTensor) -> Result<Vec<f32>, ResidentError> {
        self.ensure_alive()?;
        self.gate.settle_checked(self).map_err(|e| self.lost_or(ResidentError::Readback(e)))?;
        let client = &self.client;
        let mut out = self
            .wait(async move { client.read_async(vec![x.handle.clone()]).await })
            .await?
            .map_err(|e| self.lost_or(ResidentError::Readback(format!("{e:?}"))))?;
        if self.gate.is_open() {
            // The queue runs in order: the timestamps of the work before this are in.
            self.gate.fold();
            self.sample_memory();
        }
        let bytes = out.remove(0);
        let n = (x.len * 4).min(bytes.len());
        Ok(f32s_from_le(&bytes[..n]))
    }

    /// The first `n_words` storage words of a KV buffer, as raw bit patterns (an f16 cache
    /// packs two halves per word, so these are NOT numeric values). Copies the used
    /// prefix into a scratch buffer first, so the readback is `n_words` long — not the
    /// whole `ctx`-sized cache. Round-trips through [`Gpu::write_kv_words`]. A step of its own
    /// ([`Gpu::read_step`]), called `KV snapshot`.
    pub async fn read_kv_words(&self, kv: &KvBuffer, n_words: usize) -> Result<Vec<f32>, ResidentError> {
        self.read_step("KV snapshot", || {
            let scratch = self.empty_f32(n_words);
            self.copy(&kv.words, 0, &scratch, 0, n_words);
            Ok(scratch)
        })
        .await
    }

    /// Overwrite the first `words.len()` storage words of a KV buffer with raw bit
    /// patterns read by [`Gpu::read_kv_words`] (from a cache of the same layout).
    pub fn write_kv_words(&self, kv: &KvBuffer, words: &[f32]) {
        let src = self.upload_f32(words);
        self.copy(&src, 0, &kv.words, 0, words.len());
    }

    /// Release pooled device memory that no live handle references (after unload).
    pub fn release_unused(&self) {
        self.client.memory_cleanup();
    }

    /// Lose the device for real, as a driver reset does: every `Gpu` on it dies.
    #[cfg(feature = "test-hooks")]
    pub fn destroy_device(&self) {
        self.probe_device.destroy();
    }
}
