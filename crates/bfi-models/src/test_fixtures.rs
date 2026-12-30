//! GGUF fixtures shared by the model tests: a 1-bit Bonsai-shaped toy qwen3.

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{
    dequant_tensor, f32_to_bf16, f32_to_f16, lookup_type, quantize_row_q1_0, synthetic_blocks, GgmlType, MetaValue, StreamedTensor,
    TensorStream, TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_Q1_0,
};

pub fn pattern(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((((i * 7919 + seed * 104_729) % 2003) as f32) / 1001.5 - 1.0) * 0.5)
        .collect()
}

/// An empty one-layer F32 state of 16 rows; `recurrent` is the layer's state shape, zeros
/// for none.
pub fn one_layer_state(n_head_kv: usize, head_dim: usize, recurrent: [usize; 3]) -> crate::SeqState {
    crate::SeqState::allocate(&crate::StateLayout {
        n_layer: 1,
        n_ctx: 16,
        n_head_kv,
        head_dim,
        kv_values: Default::default(),
        n_recurrent: usize::from(recurrent[0] > 0),
        recurrent_shape: recurrent,
        kv_dtype: bfi_core::DType::F32,
    })
}

/// A trained rank-2 adapter on [`bonsai_toy`]'s layer-0 `q_proj` (128 rows) reading
/// `n_in` columns: 128 fits the toy, anything else is a shape mismatch.
pub fn toy_q_adapter(n_in: usize) -> crate::lora::LoraAdapter {
    toy_q_adapter_with_b(n_in, pattern(256, 4))
}

/// [`toy_q_adapter`] with `lora_B` (`[128, 2]`) given — all zeros for an untrained
/// adapter. The ONE toy-adapter builder the model tests use.
pub fn toy_q_adapter_with_b(n_in: usize, b: Vec<f32>) -> crate::lora::LoraAdapter {
    use crate::lora::{write_f32_tensors, LoraAdapter, LoraConfig};
    let bytes = write_f32_tensors(&[
        ("model.layers.0.self_attn.q_proj.lora_A.weight", vec![2, n_in], pattern(2 * n_in, 3)),
        ("model.layers.0.self_attn.q_proj.lora_B.weight", vec![128, 2], b),
    ]);
    let config = LoraConfig { r: 2, alpha: 16.0, rslora: false, target_modules: None, base_model: None };
    LoraAdapter::from_parts(config, &bytes).unwrap()
}

/// The adapters a streaming loader of [`bonsai_toy`] is opened with, by what they test:
/// one that fits, one of the wrong shape, one trained for another architecture.
pub fn toy_streamed_adapters() -> [(&'static str, crate::lora::LoraAdapter); 3] {
    [
        ("fits", toy_q_adapter(128)),
        ("wrong shape", toy_q_adapter(64)),
        ("another architecture", toy_q_adapter(128).with_architecture("qwen35")),
    ]
}

pub fn q1(name: &str, n_in: u64, n_out: u64, seed: usize) -> TensorWrite {
    let w = pattern((n_in * n_out) as usize, seed);
    let mut data = vec![0u8; w.len() / 128 * 18];
    for (b, c) in w.chunks(128).enumerate() {
        quantize_row_q1_0(c, &mut data[b * 18..b * 18 + 18]);
    }
    TensorWrite {
        name: name.into(),
        dims: vec![n_in, n_out],
        ty: lookup_type(TYPE_Q1_0).unwrap(),
        data,
    }
}

pub fn norm(name: &str, n: u64, seed: usize) -> TensorWrite {
    let data = pattern(n as usize, seed)
        .iter()
        .flat_map(|v| (1.0 + v * 0.2).to_le_bytes())
        .collect();
    TensorWrite {
        name: name.into(),
        dims: vec![n],
        ty: lookup_type(TYPE_F32).unwrap(),
        data,
    }
}

/// 1-bit Bonsai-shaped toy: every matrix Q1_0, GQA 2q/1kv, head_dim 64, two layers,
/// trained context 32. `tied` drops `output.weight` (the lm_head is then the token
/// embedding, as in Bonsai 1.7B / 4B); untied is Bonsai 8B's layout.
pub fn bonsai_toy(tied: bool) -> Vec<u8> {
    let (meta, t) = bonsai_toy_parts(tied);
    write_gguf(&meta, &t).unwrap()
}

/// [`bonsai_toy`] with every Q1_0 matrix stored as its dequantized F32 values: the same
/// weights, so the f32 reference for a backend that multiplies raw f32 activations (the
/// resident GPU). The CPU's integer path multiplies an 8-bit copy of the activations of
/// a Q1_0 matrix (bfi-core `simd::act`); an F32 matrix takes its f32 path.
pub fn bonsai_toy_f32(tied: bool) -> Vec<u8> {
    f32_twin(bonsai_toy_parts(tied))
}

/// The tied F32 twin, trained on `n_ctx` tokens.
pub fn bonsai_toy_f32_of(n_ctx: u32) -> Vec<u8> {
    let (mut meta, t) = bonsai_toy_parts(true);
    meta.insert("qwen3.context_length".into(), MetaValue::U32(n_ctx));
    f32_twin((meta, t))
}

/// The tied toy with a context stretched 4 times by YaRN, as the published Bonsai files
/// are, and its F32 twin. Of its 32 pairs, 3 to 10 have a blend of the two frequencies.
pub fn bonsai_toy_yarn() -> [Vec<u8>; 2] {
    bonsai_toy_yarn_from(Some(512))
}

/// [`bonsai_toy_yarn`] naming `original` as its context before the stretch. With None the
/// header names none, and the trained context (32) is it.
pub fn bonsai_toy_yarn_from(original: Option<u32>) -> [Vec<u8>; 2] {
    let parts = || {
        let (mut meta, t) = bonsai_toy_parts(true);
        meta.insert("qwen3.rope.scaling.type".into(), MetaValue::String("yarn".into()));
        meta.insert("qwen3.rope.scaling.factor".into(), MetaValue::F32(4.0));
        if let Some(n) = original {
            meta.insert("qwen3.rope.scaling.original_context_length".into(), MetaValue::U32(n));
        }
        (meta, t)
    };
    let (meta, t) = parts();
    [write_gguf(&meta, &t).unwrap(), f32_twin(parts())]
}

fn f32_twin((meta, t): (BTreeMap<String, MetaValue>, Vec<TensorWrite>)) -> Vec<u8> {
    let t: Vec<TensorWrite> = t.into_iter().map(dequantized).collect();
    write_gguf(&meta, &t).unwrap()
}

/// A one-layer qwen3 whose every matrix has type `ty`: 256 wide, whole blocks of any type.
pub fn typed_toy(ty: &'static GgmlType) -> Vec<u8> {
    let (e, vocab) = (256u64, 8u64);
    let s = |v: &str| MetaValue::String(v.into());
    let meta: BTreeMap<String, MetaValue> = [
        ("general.architecture", s("qwen3")),
        ("qwen3.block_count", MetaValue::U32(1)),
        ("qwen3.embedding_length", MetaValue::U32(e as u32)),
        ("qwen3.feed_forward_length", MetaValue::U32(e as u32)),
        ("qwen3.context_length", MetaValue::U32(32)),
        ("qwen3.attention.head_count", MetaValue::U32(2)),
        ("qwen3.attention.head_count_kv", MetaValue::U32(1)),
        ("qwen3.attention.key_length", MetaValue::U32(128)),
        ("qwen3.attention.layer_norm_rms_epsilon", MetaValue::F32(1e-6)),
        ("qwen3.rope.freq_base", MetaValue::F32(1_000_000.0)),
    ]
    .map(|(k, v)| (k.to_string(), v))
    .into();
    let mut t = vec![typed("token_embd.weight", vocab, ty, 1), norm("output_norm.weight", e, 2)];
    for (i, (name, rows)) in [("attn_q", 256), ("attn_k", 128), ("attn_v", 128), ("attn_output", 256), ("ffn_gate", 256), ("ffn_up", 256), ("ffn_down", 256)]
        .into_iter()
        .enumerate()
    {
        t.push(typed(&format!("blk.0.{name}.weight"), rows, ty, 10 + i));
    }
    for (i, (name, n)) in [("attn_norm", e), ("attn_q_norm", 128), ("attn_k_norm", 128), ("ffn_norm", e)].into_iter().enumerate() {
        t.push(norm(&format!("blk.0.{name}.weight"), n, 20 + i));
    }
    write_gguf(&meta, &t).unwrap()
}

/// `bytes` streamed in one piece: the stream (for its header) and every tensor.
pub fn streamed_whole(bytes: &[u8]) -> (TensorStream, Vec<StreamedTensor>) {
    let mut stream = TensorStream::new();
    let mut tensors = stream.push(bytes).unwrap();
    tensors.extend(stream.flush_header().unwrap());
    (stream, tensors)
}

/// `bytes` loaded as `BfiEngine`'s CPU backend does, for `n_ctx` tokens of F32 cache.
pub fn stream_session(bytes: &[u8], adapter: Option<&crate::LoraAdapter>, n_ctx: usize) -> anyhow::Result<crate::Session> {
    stream_session_onto(std::sync::Arc::new(bfi_core::CpuBackend), bytes, adapter, n_ctx)
}

/// [`stream_session`] onto `backend`.
pub fn stream_session_onto(
    backend: std::sync::Arc<dyn bfi_core::Backend>,
    bytes: &[u8],
    adapter: Option<&crate::LoraAdapter>,
    n_ctx: usize,
) -> anyhow::Result<crate::Session> {
    let (stream, tensors) = streamed_whole(bytes);
    let adapter = adapter.map(|a| std::sync::Arc::new(a.clone()));
    let mut loader = crate::StreamLoader::new_adapted(backend, stream.header().unwrap(), adapter)?;
    for t in tensors {
        loader.accept(t)?;
    }
    loader.finish(n_ctx, bfi_core::DType::F32)
}

/// A `256 x rows` matrix of `ty`: [`pattern`] in a float type, made-up blocks in a packed one.
fn typed(name: &str, rows: u64, ty: &'static GgmlType, seed: usize) -> TensorWrite {
    let n = 256 * rows as usize;
    let floats = || pattern(n, seed);
    let data = match ty.id {
        TYPE_F32 => bfi_gguf::le_bytes_of(&floats()),
        TYPE_F16 => floats().iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect(),
        TYPE_BF16 => floats().iter().flat_map(|v| f32_to_bf16(*v).to_le_bytes()).collect(),
        id => synthetic_blocks(id, n / ty.block_elems, seed as u32).unwrap(),
    };
    TensorWrite { name: name.into(), dims: vec![256, rows], ty, data }
}

fn dequantized(t: TensorWrite) -> TensorWrite {
    let mut w = vec![0.0f32; t.dims.iter().product::<u64>() as usize];
    dequant_tensor(t.ty, &t.data, &mut w).unwrap();
    let data = bfi_gguf::le_bytes_of(&w);
    TensorWrite { ty: lookup_type(TYPE_F32).unwrap(), data, ..t }
}

fn bonsai_toy_parts(tied: bool) -> (BTreeMap<String, MetaValue>, Vec<TensorWrite>) {
    let (e, d, ff, vocab) = (128u64, 64u64, 256u64, 16u64);
    let mut meta = BTreeMap::new();
    let s = |v: &str| MetaValue::String(v.into());
    meta.insert("general.architecture".into(), s("qwen3"));
    meta.insert("qwen3.block_count".into(), MetaValue::U32(2));
    meta.insert("qwen3.embedding_length".into(), MetaValue::U32(e as u32));
    meta.insert("qwen3.feed_forward_length".into(), MetaValue::U32(ff as u32));
    meta.insert("qwen3.context_length".into(), MetaValue::U32(32));
    meta.insert("qwen3.attention.head_count".into(), MetaValue::U32(2));
    meta.insert("qwen3.attention.head_count_kv".into(), MetaValue::U32(1));
    meta.insert("qwen3.attention.key_length".into(), MetaValue::U32(d as u32));
    meta.insert("qwen3.attention.layer_norm_rms_epsilon".into(), MetaValue::F32(1e-6));
    meta.insert("qwen3.rope.freq_base".into(), MetaValue::F32(1_000_000.0));
    let mut t = vec![q1("token_embd.weight", e, vocab, 1), norm("output_norm.weight", e, 2)];
    if !tied {
        t.push(q1("output.weight", e, vocab, 3));
    }
    for i in 0..2usize {
        let p = format!("blk.{i}");
        let k = 10 + i * 20;
        t.extend([
            norm(&format!("{p}.attn_norm.weight"), e, k),
            q1(&format!("{p}.attn_q.weight"), e, 2 * d, k + 1),
            q1(&format!("{p}.attn_k.weight"), e, d, k + 2),
            q1(&format!("{p}.attn_v.weight"), e, d, k + 3),
            q1(&format!("{p}.attn_output.weight"), 2 * d, e, k + 4),
            norm(&format!("{p}.attn_q_norm.weight"), d, k + 5),
            norm(&format!("{p}.attn_k_norm.weight"), d, k + 6),
            norm(&format!("{p}.ffn_norm.weight"), e, k + 7),
            q1(&format!("{p}.ffn_gate.weight"), e, ff, k + 8),
            q1(&format!("{p}.ffn_up.weight"), e, ff, k + 9),
            q1(&format!("{p}.ffn_down.weight"), ff, e, k + 10),
        ]);
    }
    (meta, t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_gguf::GgufFile;

    #[test]
    fn regression_f32_toy_carries_the_q1_toys_weights_as_f32() {
        // regression: the resident GPU tests compared the GPU (raw f32 activations) with
        // the CPU running the Q1_0 toy, whose integer path quantizes the activations to
        // Q8_0 (~7e-3 apart in the logits). Their reference is now the CPU on this twin,
        // which must hold the same weights, every one in F32.
        let q = GgufFile::from_bytes("q1.gguf", bonsai_toy(false)).unwrap();
        let f = GgufFile::from_bytes("f32.gguf", bonsai_toy_f32(false)).unwrap();
        let (qt, ft) = (&q.header().tensors, &f.header().tensors);
        assert_eq!(qt.len(), ft.len());
        assert!(qt.iter().any(|t| t.ggml_type == TYPE_Q1_0));
        for (a, b) in qt.iter().zip(ft) {
            assert_eq!((&a.name, &a.dims), (&b.name, &b.dims));
            assert_eq!(b.ggml_type, TYPE_F32, "{}", b.name);
            assert_eq!(q.dequant_f32(&a.name).unwrap(), f.dequant_f32(&b.name).unwrap(), "{}", a.name);
        }
    }
}
