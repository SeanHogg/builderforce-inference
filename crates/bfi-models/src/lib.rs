//! Architecture registry for bfi.
//!
//! Architectures self-register through [`inventory`] ([`ArchReg`]). A new model
//! is one module plus an `inventory::submit!` — the engine is not edited.
//!
//! M2: `qwen3` (dense, all full attention, Q/K-norm per head, GQA, SwiGLU).
//! M3: `qwen35` (Bonsai): hybrid gated-delta + full attention, Hadamard-folded weights.
//! Families as data (`family`): `llama` (also Mistral GGUFs), `gemma3`, `phi3`, and with
//! mixture-of-experts layers (`moe`) `qwen3moe`, `glm4moe` and `deepseek2` (whose attention
//! compresses its cache: `mla`), all on the one config-driven decoder (`dense_model`).
//! `layer_kinds`: which layers are recurrent, read once, by the load. [`sequence_shape`]: what
//! the load keeps for a sequence, from the header alone, for a plan made before it.
//! [`step_memory()`]: what a step holds on its way through the layers, from the same header.
//! Feature `webgpu`: `Qwen3Resident`, the GPU-resident qwen3 for the browser
//! (1-bit Bonsai `Q1_0`), loaded tensor-by-tensor from a stream.
//! Natively, `load_resident_model`: that model as a [`Model`], for an engine that blocks.
//! Always: `StreamLoader` → [`Session`], a model streamed onto a host-tensor
//! `Backend` (`BfiEngine`'s CPU backend). [`streamed_architectures`]: the families each
//! of `BfiEngine`'s backends accepts.
//! [`lora`]: a PEFT LoRA adapter merged into its base ([`lora::LORA_ARCHITECTURES`]) at load
//! ([`load_model_with`], `StreamLoader::new_adapted`).

mod arch;
mod decoder;
mod dense;
mod dense_model;
mod embed;
mod embed_recipes;
mod family;
pub mod gpu_codes;
mod hadamard;
mod header_shape;
mod host_ops;
pub mod kv_cache;
pub mod kv_plan;
mod layer_kinds;
pub mod lora;
mod mamba;
mod mla;
mod moe;
mod passes;
mod qwen3;
#[cfg(feature = "webgpu")]
mod qwen3_resident;
#[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
mod resident_model;
mod stream_loader;
mod qwen35;
mod rope_scaling;
mod session;
mod state;
mod step_memory;
mod streamed;
#[cfg(test)]
mod test_fixtures;
#[cfg(test)]
mod test_recording;
mod tutil;
mod weight_memory;
mod weights;

pub use arch::{
    architecture_for, check_header, load_model, load_model_with, sequence_shape, step_memory, ArchReg, Architecture, FusedTensor,
    Model,
};
#[cfg(not(target_arch = "wasm32"))]
pub use arch::{load_model_paged, PagedModel};
#[cfg(not(target_arch = "wasm32"))]
pub use moe::ExpertBudget;
pub use lora::{LoraAdapter, LoraConfig, LoraError};
pub use moe::{ExpertSizes, ExpertStats, ExpertTimes, ExpertUse, PassStopped, StopCheck};
pub use decoder::Decoder;
pub use embed_recipes::{EmbedRecipe, EMBED_RECIPES};
pub use passes::in_passes;
pub use embed::{embed_ids, embed_in_passes, embed_input_ids, l2_normalise, EMBED_NORMALISED, EMBED_POOLING, EMBED_RECIPE_REVISION};
pub use qwen3::{Qwen3Arch, ARCH_NAME as QWEN3_ARCH, QWEN3};
#[cfg(feature = "webgpu")]
pub use qwen3_resident::{KvDoesNotFit, KvRoom, Qwen3Resident, Qwen3ResidentLoader, PREFILL_CHUNK, PREFILL_YIELD_CHUNKS};
#[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
pub use resident_model::{
    load_resident_model, measurable_gpu, GpuFailure, MeasurableGpu, Meter, RequestMeter, ResidentModel, SlotBusy,
};
pub use stream_loader::StreamLoader;
pub use session::{prompt_groups, Session, CONTEXT_EXCEEDED};
pub use kv_plan::{served_context, KvShape, KvValues, SequenceShape};
pub use step_memory::StepMemory;
pub use qwen35::{Qwen35Arch, ARCH_NAME as QWEN35_ARCH, QWEN35};
pub use streamed::{streamed_architectures, streamed_weight_types, StreamBackend};
pub use state::{
    kv_rows, Checkpoint, HostState, Logits, Rewind, Saved, SeqState, SeqStore, Snapshot, StateCaps, StateLayout, StateRows,
};
pub use weight_memory::weight_memory;

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
