//! The model families `BfiEngine` streams, as ONE table: which `general.architecture` each
//! of its backends accepts, and how the CPU loader (`crate::stream_loader`) opens and
//! assembles it. The loaders' check ([`accepted`]) and `BfiEngine.support()`
//! ([`streamed_architectures`]) read the same rows. The file loader
//! ([`crate::load_model`]: the `bfi` CLI and server) accepts more: every [`crate::ArchReg`].
//!
//! Before a backend is added to a family's row, a real file of that family must have run on
//! it with the output checked (for the CPU: scripts/family-check.mjs, in Node and Chrome. Its
//! `qwen3moe` file is a small one, 4 experts of 0.6B; Qwen3 30B-A3B ran in the native engine
//! only. `glm4moe` is listed without that check, as no whole model of it is small enough: GLM 4.5
//! Air ran in the native engine, with llama.cpp's text on each of two prompts by one of two K/V types,
//! and the tests compare the two loads of a toy bit for bit). Accepting a family does not promise every file of it: a load still refuses
//! the tensor types, RoPE scalings and adapters it cannot run.
//!
//! The same file may answer differently in a browser and on a desktop where two tokens are
//! nearly equal: the AVX2 and NEON kernels for quantized weights round activations to 8 bits,
//! the wasm ones do not.

use std::sync::Arc;

use anyhow::{anyhow, bail, Context};
use bfi_core::{resident_supports, Backend, DType, Tensor};
use bfi_gguf::{ModelHeader, TYPES};

use crate::arch::Model;
use crate::dense_model::open_streamed;
#[cfg(test)]
use crate::family::registry::DEEPSEEK2;
use crate::family::registry::{GEMMA3, GLM4MOE, LLAMA, PHI3, QWEN3MOE};
use crate::kv_plan::SequenceShape;
use crate::lora::LoraAdapter;
use crate::mamba;
use crate::moe::{ExpertStore, MoeSpec};
use crate::qwen3::{self, Qwen3Config};
use crate::qwen35;

/// One of `BfiEngine`'s backends, each with its own loader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamBackend {
    Cpu,
    WebGpu,
}

/// Gives the named tensor, or `None` for one the GGUF does not carry.
pub(crate) type Take<'a> = dyn FnMut(&dyn Backend, &str) -> anyhow::Result<Option<Tensor>> + 'a;

/// Tensor `name` of `take`, which must have it.
pub(crate) fn required(take: &mut Take<'_>, backend: &dyn Backend, name: &str) -> anyhow::Result<Tensor> {
    take(backend, name)?.with_context(|| format!("missing tensor {name}"))
}

/// State whose context limit is set once the host has budgeted the sequence.
pub(crate) enum StreamContext<'a> {
    Attention(&'a mut Qwen3Config),
    Recurrent { shape: SequenceShape, limit: &'a mut usize },
}

impl StreamContext<'_> {
    pub(crate) fn configure(self, n_ctx: usize, kv: DType) {
        match self {
            Self::Attention(base) => {
                base.cap_context(n_ctx);
                base.set_kv_dtype(kv);
            }
            Self::Recurrent { limit, .. } => *limit = n_ctx.min(*limit).max(1),
        }
    }
}

/// A family's parsed header, ready to become a model once its tensors have arrived.
pub(crate) trait StreamedConfig: Send {
    fn context(&mut self) -> StreamContext<'_>;

    /// Only attention families can load experts.
    fn attention(&mut self) -> anyhow::Result<&mut Qwen3Config> {
        match self.context() {
            StreamContext::Attention(base) => Ok(base),
            StreamContext::Recurrent { .. } => bail!("a recurrent-only model has no attention layers"),
        }
    }

    /// What a sequence of the model keeps at its trained context.
    fn sequence_shape(&mut self) -> SequenceShape {
        match self.context() {
            StreamContext::Attention(base) => base.kv_shape().into(),
            StreamContext::Recurrent { shape, .. } => shape,
        }
    }

    /// `adapter`, whose deltas are to plain weights, for weights the file stores in another
    /// form; `None` when it stores them plain.
    fn stored_adapter(&self, _backend: &dyn Backend, _adapter: &LoraAdapter) -> anyhow::Result<Option<LoraAdapter>> {
        Ok(None)
    }

    /// The routing of a model with experts. Such a one is assembled with those of
    /// [`Self::set_experts`]; `take` never gives them.
    fn moe(&self) -> Option<MoeSpec> {
        None
    }

    fn set_experts(&mut self, _experts: Arc<dyn ExpertStore>) {}
}

/// How a family's config becomes its model.
pub(crate) trait Assemble: StreamedConfig {
    type Built: Model + 'static;

    /// Build the model from the tensors `take` gives.
    fn assemble(self, backend: Arc<dyn Backend>, take: &mut Take<'_>) -> anyhow::Result<Self::Built>;
}

/// [`Assemble`] for a config whose family is known only at run time.
pub(crate) trait AssembleBoxed: StreamedConfig {
    fn assemble_boxed(self: Box<Self>, backend: Arc<dyn Backend>, take: &mut Take<'_>) -> anyhow::Result<Box<dyn Model>>;
}

impl<C: Assemble> AssembleBoxed for C {
    fn assemble_boxed(self: Box<Self>, backend: Arc<dyn Backend>, take: &mut Take<'_>) -> anyhow::Result<Box<dyn Model>> {
        Ok(Box::new((*self).assemble(backend, take)?))
    }
}

/// One row: a family and the backends that load it.
pub(crate) struct StreamedFamily {
    /// `general.architecture`.
    name: &'static str,
    backends: &'static [StreamBackend],
    open: fn(&ModelHeader) -> anyhow::Result<Box<dyn AssembleBoxed>>,
}

static FAMILIES: &[StreamedFamily] = &[
    StreamedFamily {
        name: qwen3::ARCH_NAME,
        backends: &[StreamBackend::Cpu, StreamBackend::WebGpu],
        open: |header| Ok(Box::new(qwen3::dense_config(header)?)),
    },
    StreamedFamily { name: mamba::ARCH_NAME, backends: &[StreamBackend::Cpu], open: mamba::open_streamed },
    // Mistral files too.
    StreamedFamily { name: LLAMA.name, backends: &[StreamBackend::Cpu], open: |header| open_streamed(&LLAMA, header) },
    StreamedFamily { name: GEMMA3.name, backends: &[StreamBackend::Cpu], open: |header| open_streamed(&GEMMA3, header) },
    StreamedFamily { name: PHI3.name, backends: &[StreamBackend::Cpu], open: |header| open_streamed(&PHI3, header) },
    // Qwen3.5 and Bonsai 2.
    StreamedFamily {
        name: qwen35::ARCH_NAME,
        backends: &[StreamBackend::Cpu],
        open: |header| Ok(Box::new(qwen35::parse_config(header)?)),
    },
    StreamedFamily { name: QWEN3MOE.name, backends: &[StreamBackend::Cpu], open: |header| open_streamed(&QWEN3MOE, header) },
    // GLM 4.5 to 4.7. GLM 4.7 Flash is a `deepseek2`.
    StreamedFamily { name: GLM4MOE.name, backends: &[StreamBackend::Cpu], open: |header| open_streamed(&GLM4MOE, header) },
];

/// Families the CPU loader can open, but no backend accepts: the tests load their toys, and no
/// full-size file has run yet. A row moves to [`FAMILIES`] once one has, with its output checked.
#[cfg(test)]
static UNLISTED: &[StreamedFamily] =
    &[StreamedFamily { name: DEEPSEEK2.name, backends: &[], open: |header| open_streamed(&DEEPSEEK2, header) }];

impl StreamedFamily {
    /// Parse `header` (whose `general.architecture` is this family), refusing what the
    /// family's file load refuses.
    pub(crate) fn open(&self, header: &ModelHeader) -> anyhow::Result<Box<dyn AssembleBoxed>> {
        (self.open)(header)
    }
}

/// The `general.architecture` values `backend`'s loader accepts.
pub fn streamed_architectures(backend: StreamBackend) -> Vec<&'static str> {
    FAMILIES.iter().filter(|f| f.backends.contains(&backend)).map(|f| f.name).collect()
}

/// The tensor types `backend`'s loader accepts for a weight matrix, by GGML name (`Q4_K`,
/// not the file-level `Q4_K_M`), read from the check each loader makes. A tensor of one
/// dimension (a norm) is widened to f32 on both backends, so it may have any type a GGUF
/// here can hold; the token embedding and the output head are matrices like the others.
pub fn streamed_weight_types(backend: StreamBackend) -> Vec<&'static str> {
    let runs: fn(u32) -> bool = match backend {
        StreamBackend::Cpu => |id| DType::from_ggml(id).is_some(),
        StreamBackend::WebGpu => resident_supports,
    };
    TYPES.iter().filter(|t| runs(t.held().id)).map(|t| t.name).collect()
}

/// The family of a streamed `header`, refusing one `backend` does not accept: the check both
/// streaming loaders start with. `engine` names the loader in the refusal.
pub(crate) fn accepted(header: &ModelHeader, backend: StreamBackend, engine: &str) -> anyhow::Result<&'static StreamedFamily> {
    let arch = header
        .architecture()
        .ok_or_else(|| anyhow!("GGUF missing metadata key general.architecture"))?;
    match FAMILIES.iter().find(|f| f.name == arch && f.backends.contains(&backend)) {
        Some(family) => Ok(family),
        None => bail!(
            "architecture '{arch}' is not supported by the {engine} ({} only)",
            streamed_architectures(backend).join(", ")
        ),
    }
}

/// The config of a streamed `header` for the CPU loader, of an [`UNLISTED`] family too.
#[cfg(test)]
pub(crate) fn open_unlisted(header: &ModelHeader, engine: &str) -> anyhow::Result<Box<dyn AssembleBoxed>> {
    match UNLISTED.iter().find(|f| Some(f.name) == header.architecture()) {
        Some(family) => family.open(header),
        None => accepted(header, StreamBackend::Cpu, engine)?.open(header),
    }
}

#[cfg(test)]
mod tests;
