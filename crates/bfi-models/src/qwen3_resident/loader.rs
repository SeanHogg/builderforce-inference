//! Streaming load: [`Qwen3ResidentLoader`] uploads each tensor as
//! [`bfi_gguf::TensorStream`] completes it, then assembles a [`Qwen3Resident`].

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{anyhow, ensure, Context, Result};
use bfi_core::resident::{check_buffer_size, check_weight_type, DeviceTensor, Gpu, ResidentError, Weight, RESIDENT_WEIGHT_TYPES};
use bfi_gguf::{dequant_tensor, lookup_type, require_type, ModelHeader, StreamedTensor, TensorInfo};

use super::{Layer, Qwen3Resident};
use crate::kv_plan::KvShape;
use crate::lora::{LoraAdapter, MergedType, StreamMerge};
use crate::qwen3::{streamed_base, Qwen3Config};
use crate::weight_memory::held_bytes;
use crate::weights::held_blocks;

/// The engine named when a streamed header is refused ([`streamed_base`]).
const ENGINE: &str = "WebGPU engine";

enum Slot {
    Matrix(Weight),
    Vector(DeviceTensor),
}

/// Collects streamed tensors into device buffers, then assembles the model.
pub struct Qwen3ResidentLoader {
    pub(super) gpu: Gpu,
    cfg: Qwen3Config,
    tensors: HashMap<String, Slot>,
    device_bytes: u64,
    params: u64,
    /// The LoRA adapter merged on the CPU into its targets before they are uploaded.
    merge: Option<StreamMerge>,
}

/// The tensors of `header` that are uploaded packed, and whether `adapter` changes each.
fn matrices<'a>(header: &'a ModelHeader, adapter: Option<&'a LoraAdapter>) -> impl Iterator<Item = (&'a TensorInfo, bool)> {
    header
        .tensors
        .iter()
        .filter(|t| t.dims.len() > 1)
        .map(move |t| (t, adapter.is_some_and(|a| a.delta_for(&t.name).is_some())))
}

impl Qwen3ResidentLoader {
    pub fn new(gpu: Gpu, header: &ModelHeader) -> Result<Self> {
        Self::new_adapted(gpu, header, None)
    }

    /// [`Self::new`], merging `adapter` into the tensors it targets: each target is merged
    /// on the CPU (the same merge the CPU loaders use) and uploaded as
    /// [`Self::merged_type`]. The adapter is checked against `header` here.
    pub fn new_adapted(gpu: Gpu, header: &ModelHeader, adapter: Option<Arc<LoraAdapter>>) -> Result<Self> {
        let (cfg, merge) = streamed_base(header, ENGINE, adapter)?;
        Ok(Self { gpu, cfg, tensors: HashMap::new(), device_bytes: 0, params: 0, merge })
    }

    /// What this loader refuses by a file's header alone, before a device holds any of it:
    /// everything [`Self::new_adapted`] checks, then the type each matrix is uploaded as.
    pub fn check(header: &ModelHeader, adapter: Option<Arc<LoraAdapter>>) -> Result<()> {
        streamed_base(header, ENGINE, adapter.clone())?;
        for (t, merged) in matrices(header, adapter.as_deref()) {
            let ggml_type = if merged { Self::merged_type().ggml_type() } else { t.ggml_type };
            check_weight_type(&t.name, lookup_type(ggml_type).map_or(ggml_type, |ty| ty.held().id))?;
        }
        Ok(())
    }

    /// The first native K-quant matrix that would stay packed after applying the adapter.
    /// Keep these GPU kernels opt-in while their performance is being evaluated.
    #[cfg(not(target_family = "wasm"))]
    pub fn explicit_gpu_only<'a>(header: &'a ModelHeader, adapter: Option<&'a LoraAdapter>) -> Option<&'a TensorInfo> {
        matrices(header, adapter).find_map(|(t, merged)| {
            (!merged && matches!(t.ggml_type, bfi_gguf::TYPE_Q4_K | bfi_gguf::TYPE_Q6_K)).then_some(t)
        })
    }

    /// Every matrix fits one buffer of a device whose largest is `max_buffer_bytes`. A merged
    /// adapter target is not in the file as it is uploaded: [`LoraAdapter::largest_merged`].
    pub fn check_buffers(header: &ModelHeader, adapter: Option<&LoraAdapter>, max_buffer_bytes: u64) -> Result<(), ResidentError> {
        for (t, _) in matrices(header, adapter).filter(|(_, merged)| !merged) {
            check_buffer_size(&t.name, held_bytes(t).unwrap_or(0), max_buffer_bytes)?;
        }
        Ok(())
    }

    /// The type a merged adapter target is uploaded as: F16 when the resident path runs
    /// F16 matrices ([`RESIDENT_WEIGHT_TYPES`]), else F32.
    pub fn merged_type() -> MergedType {
        MergedType::for_resident(RESIDENT_WEIGHT_TYPES)
    }

    /// Upload one tensor. Matrices stay packed (an adapter target is uploaded merged, as
    /// [`Self::merged_type`]); an unsupported weight type fails with
    /// [`bfi_core::resident::ResidentError::UnsupportedType`] (downcastable).
    pub fn accept(&mut self, t: StreamedTensor) -> Result<()> {
        let t = match &mut self.merge {
            Some(merge) => merge.resident(t, Self::merged_type())?,
            None => t,
        };
        let info = t.info;
        self.params += info.n_elems();
        let slot = if info.dims.len() <= 1 {
            let ty = require_type(info.ggml_type, &info.name)?;
            let mut v = vec![0.0f32; info.n_elems() as usize];
            dequant_tensor(ty, &t.bytes, &mut v)
                .with_context(|| format!("dequant {}", info.name))?;
            self.device_bytes += (v.len() * 4) as u64;
            Slot::Vector(self.gpu.upload_f32(&v))
        } else {
            let ty = require_type(info.ggml_type, &info.name)?;
            let bytes = held_blocks(ty, t.bytes.into()).with_context(|| format!("placing {}", info.name))?;
            let w = self
                .gpu
                .upload_weight(&info.name, ty.held().id, &info.dims, &bytes)?;
            self.device_bytes += w.device_bytes() as u64;
            Slot::Matrix(w)
        };
        self.tensors.insert(info.name, slot);
        Ok(())
    }

    /// Bytes uploaded so far.
    pub fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    /// Context length the GGUF was trained for (`qwen3.context_length`).
    pub fn trained_ctx(&self) -> usize {
        self.cfg.n_ctx
    }

    /// The KV-relevant shape, for [`crate::kv_plan::served_context`].
    pub fn kv_shape(&self) -> KvShape {
        self.cfg.kv_shape()
    }

    /// Assemble the model with a KV cache of `n_ctx` tokens, stored as f16
    /// when `kv_f16` (half the memory) else f32. `max_binding_bytes` is the
    /// device's largest storage binding; it sizes the prefill chunk.
    /// Shorthand for [`Self::assemble`] + [`Qwen3Resident::allocate_kv`].
    pub fn finish(self, n_ctx: usize, kv_f16: bool, max_binding_bytes: u64) -> Result<Qwen3Resident> {
        let mut model = self.assemble(kv_f16, max_binding_bytes)?;
        model.allocate_kv(n_ctx);
        Ok(model)
    }

    /// Assemble the model's weights with no KV cache yet. The caller then
    /// [`Qwen3Resident::allocate_kv`]s, and may retry smaller contexts when the
    /// allocation fails without re-uploading any weight.
    pub fn assemble(mut self, kv_f16: bool, max_binding_bytes: u64) -> Result<Qwen3Resident> {
        if let Some(merge) = self.merge.take() {
            merge.finish()?;
        }
        let tok_embd = self.matrix("token_embd.weight")?;
        let mut cfg = self.cfg;
        cfg.n_vocab = tok_embd.n_out as usize;
        ensure!(
            tok_embd.n_in as usize == cfg.n_embd,
            "token_embd n_embd {} != embedding_length {}",
            tok_embd.n_in,
            cfg.n_embd
        );
        // Bonsai 8B ships an untied lm_head; 1.7B / 4B tie it to the embeddings.
        let output = match self.tensors.remove("output.weight") {
            Some(Slot::Matrix(w)) => w,
            Some(Slot::Vector(_)) => return Err(anyhow!("output.weight must be a matrix")),
            None => tok_embd.clone(),
        };
        ensure!(
            output.n_in as usize == cfg.n_embd && output.n_out as usize == cfg.n_vocab,
            "output.weight is {}x{}, expected {}x{}",
            output.n_out,
            output.n_in,
            cfg.n_vocab,
            cfg.n_embd
        );
        self.cfg = cfg;
        let output_norm = self.vector("output_norm.weight", self.cfg.n_embd)?;
        let mut layers = Vec::with_capacity(self.cfg.n_layer);
        for i in 0..self.cfg.n_layer {
            layers.push(self.layer(i)?);
        }

        let kv_row = self.cfg.n_head_kv * self.cfg.head_dim;
        ensure!(!kv_f16 || kv_row.is_multiple_of(2), "f16 KV needs an even n_head_kv·head_dim, got {kv_row}");
        let rope = self.gpu.rope_table(&self.cfg.rope(), self.cfg.head_dim);

        Ok(Qwen3Resident {
            gpu: self.gpu,
            cfg: self.cfg,
            n_ctx: 0,
            kv_f16,
            max_binding_bytes,
            prefill_chunk: 1,
            params: self.params,
            rope,
            tok_embd,
            output,
            output_norm,
            layers,
            k: Vec::new(),
            v: Vec::new(),
            n_past: 0,
        })
    }

    fn matrix(&mut self, name: &str) -> Result<Weight> {
        match self.tensors.remove(name) {
            Some(Slot::Matrix(w)) => Ok(w),
            Some(Slot::Vector(_)) => Err(anyhow!("{name} must be a matrix")),
            None => Err(anyhow!("missing tensor {name}")),
        }
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<DeviceTensor> {
        match self.tensors.remove(name) {
            Some(Slot::Vector(v)) if v.len == len => Ok(v),
            Some(Slot::Vector(v)) => Err(anyhow!("{name} has {} elements, expected {len}", v.len)),
            Some(Slot::Matrix(_)) => Err(anyhow!("{name} must be a vector")),
            None => Err(anyhow!("missing tensor {name}")),
        }
    }

    fn layer(&mut self, i: usize) -> Result<Layer> {
        let c = &self.cfg;
        let (e, d, q_out, kv_out, ff) = (
            c.n_embd,
            c.head_dim,
            c.n_head * c.head_dim,
            c.n_head_kv * c.head_dim,
            c.n_ff,
        );
        let p = format!("blk.{i}");
        let layer = Layer {
            attn_norm: self.vector(&format!("{p}.attn_norm.weight"), e)?,
            wq: self.matrix(&format!("{p}.attn_q.weight"))?,
            wk: self.matrix(&format!("{p}.attn_k.weight"))?,
            wv: self.matrix(&format!("{p}.attn_v.weight"))?,
            wo: self.matrix(&format!("{p}.attn_output.weight"))?,
            q_norm: self.vector(&format!("{p}.attn_q_norm.weight"), d)?,
            k_norm: self.vector(&format!("{p}.attn_k_norm.weight"), d)?,
            ffn_norm: self.vector(&format!("{p}.ffn_norm.weight"), e)?,
            gate: self.matrix(&format!("{p}.ffn_gate.weight"))?,
            up: self.matrix(&format!("{p}.ffn_up.weight"))?,
            down: self.matrix(&format!("{p}.ffn_down.weight"))?,
        };
        for (w, n_in, n_out, name) in [
            (&layer.wq, e, q_out, "attn_q"),
            (&layer.wk, e, kv_out, "attn_k"),
            (&layer.wv, e, kv_out, "attn_v"),
            (&layer.wo, q_out, e, "attn_output"),
            (&layer.gate, e, ff, "ffn_gate"),
            (&layer.up, e, ff, "ffn_up"),
            (&layer.down, ff, e, "ffn_down"),
        ] {
            ensure!(
                w.n_in as usize == n_in && w.n_out as usize == n_out,
                "blk.{i}.{name} is {}x{} (out x in), expected {n_out}x{n_in}",
                w.n_out,
                w.n_in
            );
        }
        Ok(layer)
    }
}
