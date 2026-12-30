//! The registered dense families: one [`Family`] entry each, self-registered like qwen3.
//! A new dense family is a new entry here (plus its tensor-name or norm variant in
//! [`Family`] if it needs one), never a new forward pass.

use std::sync::Arc;

use bfi_core::Backend;
use bfi_gguf::{GgufFile, ModelHeader};

use super::{Family, Fused, QueryScale, SwaLayers};
use crate::arch::{ArchReg, Architecture, FusedTensor, Model};
use crate::dense::Act;
use crate::kv_plan::{KvShape, SequenceShape};
use crate::lora::LoraAdapter;
use crate::moe::{Gating, MoeRules};
use crate::streamed::StreamedConfig;

/// `llama`: Llama 1/2, TinyLlama, SmolLM, and Mistral 7B-style GGUFs (written as `llama`).
/// RoPE NORM; Llama 3.1+ frequency factors are refused for now (`crate::rope_scaling`).
pub(crate) static LLAMA: Family = Family {
    name: "llama",
    neox: false,
    act: Act::SwiGlu,
    qk_norm: false,
    qk_norm_optional: false,
    qkv_bias: false,
    ffn_norm: "ffn_norm",
    post_norms: false,
    embed_scale: false,
    fused: Fused::None,
    swa: SwaLayers::None,
    default_rope_base: 10_000.0,
    swa_rope_base: 10_000.0,
    query_scale: QueryScale::HeadDim,
    moe: None,
};

/// `gemma3`: GeGLU, Q/K norm, sandwich norms, `√n_embd` embedding scale, 5 local
/// (sliding-window, RoPE base 10 000 unless the header gives one) layers per global one
/// unless the header has a pattern. The GGUF norms already
/// carry Gemma's `+1` (the converter adds it). Logits tied to the embedding.
pub(crate) static GEMMA3: Family = Family {
    name: "gemma3",
    neox: true,
    act: Act::GeGluTanh,
    qk_norm: true,
    qk_norm_optional: false,
    qkv_bias: false,
    ffn_norm: "ffn_norm",
    post_norms: true,
    embed_scale: true,
    fused: Fused::None,
    swa: SwaLayers::AllButEveryNth(6),
    default_rope_base: 1_000_000.0,
    swa_rope_base: 10_000.0,
    // llama.cpp LLM_ARCH_GEMMA3: 62 layers = LLM_TYPE_27B, the one size whose scale is
    // `1/√(n_embd/n_head)` (1B/4B/12B keep `1/√head_dim` though their ratio differs too).
    query_scale: QueryScale::EmbdPerHeadAtLayers(&[62]),
    moe: None,
};

/// `phi3`: fused `attn_qkv` and gate/up, RoPE NEOX. The long-context (128k) variants'
/// RoPE factors are refused for now. A `const` so a test variant can be `..PHI3_FAMILY`.
pub(crate) static PHI3: Family = PHI3_FAMILY;
pub(crate) const PHI3_FAMILY: Family = Family {
    name: "phi3",
    neox: true,
    act: Act::SwiGlu,
    qk_norm: false,
    qk_norm_optional: false,
    qkv_bias: false,
    ffn_norm: "ffn_norm",
    post_norms: false,
    embed_scale: false,
    fused: Fused::QkvAndGateUp,
    swa: SwaLayers::None,
    default_rope_base: 10_000.0,
    swa_rope_base: 10_000.0,
    query_scale: QueryScale::HeadDim,
    moe: None,
};

/// `qwen3moe`: Qwen3 30B-A3B and 235B-A22B. qwen3's attention; llama.cpp's graph fixes the
/// routing, and every layer has experts.
pub(crate) static QWEN3MOE: Family = Family {
    name: "qwen3moe",
    neox: true,
    act: Act::SwiGlu,
    qk_norm: true,
    qk_norm_optional: false,
    qkv_bias: false,
    ffn_norm: "ffn_norm",
    post_norms: false,
    embed_scale: false,
    fused: Fused::None,
    swa: SwaLayers::None,
    default_rope_base: 10_000.0,
    swa_rope_base: 10_000.0,
    query_scale: QueryScale::HeadDim,
    moe: Some(MoeRules { reads_header: false, gating: Gating::Softmax, normalise: true, bias: false }),
};

/// `glm4moe`: GLM 4.5, 4.5 Air, 4.6 and 4.7. RoPE over the header's `rope.dimension_count`,
/// half a head; its MTP blocks are not run (`crate::layer_kinds`). A `const` for the list of
/// architectures that have them.
pub(crate) static GLM4MOE: Family = GLM4MOE_FAMILY;
pub(crate) const GLM4MOE_FAMILY: Family = Family {
    name: "glm4moe",
    neox: true,
    act: Act::SwiGlu,
    qk_norm: true,
    qk_norm_optional: true,
    qkv_bias: true,
    ffn_norm: "post_attention_norm",
    post_norms: false,
    embed_scale: false,
    fused: Fused::None,
    swa: SwaLayers::None,
    default_rope_base: 10_000.0,
    swa_rope_base: 10_000.0,
    query_scale: QueryScale::HeadDim,
    moe: Some(MoeRules { reads_header: true, gating: Gating::Sigmoid, normalise: false, bias: true }),
};

inventory::submit! { ArchReg(&LLAMA) }
inventory::submit! { ArchReg(&GEMMA3) }
inventory::submit! { ArchReg(&PHI3) }
inventory::submit! { ArchReg(&QWEN3MOE) }
inventory::submit! { ArchReg(&GLM4MOE) }

impl Architecture for Family {
    fn name(&self) -> &'static str {
        self.name
    }

    fn kv_shape(&self, header: &ModelHeader) -> anyhow::Result<KvShape> {
        Ok(self.parse(header)?.base.kv_shape())
    }

    fn sequence_shape(&self, header: &ModelHeader) -> anyhow::Result<SequenceShape> {
        Ok(self.parse(header)?.base.sequence_shape())
    }

    fn splits(&self, name: &str) -> bool {
        self.fused.splits(name)
    }

    fn fused_tensors(&self, header: &ModelHeader) -> anyhow::Result<Vec<FusedTensor>> {
        if self.fused == Fused::None {
            return Ok(Vec::new());
        }
        // `ffn_up` is fused in the checkpoint already: no adapter has its parts.
        let base = self.parse(header)?.base;
        let dims = base.layer_dims();
        Ok((0..base.n_layer).map(|layer| FusedTensor::new(layer, dims.qkv_parts(dims.q_out()))).collect())
    }

    fn load_gguf_adapted(
        &self,
        file: &GgufFile,
        backend: Arc<dyn Backend>,
        adapter: Option<&LoraAdapter>,
    ) -> anyhow::Result<Box<dyn Model>> {
        Ok(Box::new(crate::dense_model::load(self, file, backend, adapter)?))
    }
}
