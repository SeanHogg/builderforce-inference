//! The fit of a hybrid whose header gives the delta layers' own shape (`qwen35.ssm.*`),
//! against the state a loaded model fills.

use std::collections::BTreeMap;
use std::sync::Arc;

use bfi_core::{CpuBackend, Storage, Tensor};
use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{le_bytes_of, lookup_type, GgufFile, MetaValue, TYPE_F32};
use bfi_models::SeqState;

use super::*;

/// Residual width, and the full layer's two query heads of 4 over one K/V head.
const WIDTH: u64 = 8;
/// The delta layers' Q/K heads, V heads and head width: not the full layer's heads.
const K_HEADS: u64 = 2;
const V_HEADS: u64 = 4;
const STATE: u64 = 4;
/// Tokens the causal conv sees.
const KERNEL: u64 = 4;
/// Q, K and V side by side, what the conv runs over.
const CHANNELS: u64 = (2 * K_HEADS + V_HEADS) * STATE;
const CTX: usize = 8;

/// Blocks delta, full, delta and one MTP block; `ssm` leaves the `ssm.*` keys in.
fn toy(ssm: bool) -> Vec<u8> {
    let v_out = V_HEADS * STATE;
    let mut keys = vec![
        ("block_count", 4),
        ("nextn_predict_layers", 1),
        ("full_attention_interval", 2),
        ("embedding_length", WIDTH),
        ("feed_forward_length", 2 * WIDTH),
        ("context_length", CTX as u64),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 4),
        ("rope.dimension_count", 4),
    ];
    if ssm {
        keys.extend([
            ("ssm.group_count", K_HEADS),
            ("ssm.time_step_rank", V_HEADS),
            ("ssm.state_size", STATE),
            ("ssm.conv_kernel", KERNEL),
            ("ssm.inner_size", v_out),
        ]);
    }
    let mut meta = BTreeMap::from([("general.architecture".to_string(), MetaValue::String("qwen35".into()))]);
    meta.extend(keys.into_iter().map(|(key, v)| (format!("qwen35.{key}"), MetaValue::U32(v as u32))));

    let mut shapes: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![WIDTH, 4]),
        ("output_norm.weight".into(), vec![WIDTH]),
        ("blk.3.attn_norm.weight".into(), vec![WIDTH]),
        ("blk.1.attn_q.weight".into(), vec![WIDTH, 2 * WIDTH]),
        ("blk.1.attn_k.weight".into(), vec![WIDTH, 4]),
        ("blk.1.attn_v.weight".into(), vec![WIDTH, 4]),
        ("blk.1.attn_output.weight".into(), vec![WIDTH, WIDTH]),
        ("blk.1.attn_q_norm.weight".into(), vec![4]),
        ("blk.1.attn_k_norm.weight".into(), vec![4]),
    ];
    for i in [0, 2] {
        shapes.extend(
            [
                ("attn_qkv.weight", vec![WIDTH, CHANNELS]),
                ("attn_gate.weight", vec![WIDTH, v_out]),
                ("ssm_conv1d.weight", vec![KERNEL, CHANNELS]),
                ("ssm_beta.weight", vec![WIDTH, V_HEADS]),
                ("ssm_alpha.weight", vec![WIDTH, V_HEADS]),
                ("ssm_dt.bias", vec![V_HEADS]),
                ("ssm_a", vec![V_HEADS]),
                ("ssm_norm.weight", vec![STATE]),
                ("ssm_out.weight", vec![v_out, WIDTH]),
            ]
            .map(|(name, dims)| (format!("blk.{i}.{name}"), dims)),
        );
    }
    for i in 0..3 {
        shapes.extend(
            [
                ("attn_norm", vec![WIDTH]),
                ("post_attention_norm", vec![WIDTH]),
                ("ffn_gate", vec![WIDTH, 2 * WIDTH]),
                ("ffn_up", vec![WIDTH, 2 * WIDTH]),
                ("ffn_down", vec![2 * WIDTH, WIDTH]),
            ]
            .map(|(name, dims)| (format!("blk.{i}.{name}.weight"), dims)),
        );
    }
    let tensors: Vec<TensorWrite> = shapes
        .into_iter()
        .map(|(name, dims)| {
            let n = dims.iter().product::<u64>() as usize;
            TensorWrite { name, dims, ty: lookup_type(TYPE_F32).unwrap(), data: le_bytes_of(&vec![0.05f32; n]) }
        })
        .collect();
    write_gguf(&meta, &tensors).unwrap()
}

fn shape_of(gguf: &[u8], kv_dtype: DType) -> FitShape {
    FitShape::from_header_as(&ModelHeader::from_bytes(gguf).unwrap(), CTX, kv_dtype).unwrap()
}

/// The bytes `tensors` hold.
fn bytes<'a>(tensors: impl IntoIterator<Item = &'a Tensor>) -> u64 {
    let of = |t: &Tensor| match &t.storage {
        Storage::F32(values) => std::mem::size_of_val(&values[..]),
        Storage::Quant { bytes, .. } => bytes.len(),
    };
    tensors.into_iter().map(|t| of(t) as u64).sum()
}

#[test]
fn regression_a_hybrids_fit_is_the_state_its_layers_fill() {
    // regression: a delta layer was sized as n_kv_heads × head_dim² (here 16 values, not
    // 160), without its conv history, and the MTP block as a full-attention layer.
    let gguf = toy(true);
    let model = bfi_models::load_model(&GgufFile::from_bytes("toy.gguf", gguf.clone()).unwrap(), Arc::new(CpuBackend)).unwrap();
    // A row of 4 values is not a whole block of q8_0, so that cache is f32, in the estimate too.
    for (asked, kept) in [(DType::F32, DType::F32), (DType::F16, DType::F16), (DType::Q8_0, DType::F32)] {
        let layout = bfi_models::StateLayout { kv_dtype: asked, ..model.state_layout() };
        assert_eq!((layout.n_layer, layout.n_ctx), (3, CTX), "the trunk alone keeps state");
        let mut state = SeqState::allocate(&layout);
        // More tokens than the conv history holds, so that it is full.
        model.forward(&[0, 1, 2, 3, 0], &[0, 1, 2, 3, 4], &mut state).unwrap();
        let state = state.host().unwrap();
        assert_eq!(state.k[1].dtype, kept);

        let shape = shape_of(&gguf, asked);
        assert_eq!((shape.full_attn_layers, shape.delta_net_layers), (1, 2));
        assert_eq!(shape.kv_cache_bytes(), bytes([&state.k[1], &state.v[1]]), "{asked:?}");
        // A delta layer's conv history is `n_layer` entries after its state.
        let filled = [0, 2].into_iter().flat_map(|i| [i, layout.n_layer + i]).map(|i| state.recurrent[i].as_ref().unwrap());
        assert_eq!(shape.recurrent_bytes(), bytes(filled));
        assert_eq!(shape.recurrent_bytes(), 2 * 4 * (4 * 4 * 4 + 3 * 32));
    }
}

#[test]
fn a_header_without_the_delta_shape_keeps_the_closed_form() {
    let shape = shape_of(&toy(false), DType::F32);
    assert_eq!(shape.delta_layer_values, None);
    assert_eq!((shape.full_attn_layers, shape.delta_net_layers), (1, 2), "the MTP block is not a layer");
    assert_eq!(shape.recurrent_bytes(), 2 * 4 * 4 * 4, "two layers of one K/V head of 4 × 4 f32");
}

#[test]
fn regression_a_key_only_qwen35_reads_does_not_shrink_another_architectures_fit() {
    // regression: `nextn_predict_layers` came off the blocks of every architecture, though
    // the qwen3 load runs all 28: a KV cache of 1 layer with 27, and of none with 28.
    let kv = |mtp: Option<u32>| {
        let sizes = [("block_count", 28), ("embedding_length", 2048), ("attention.head_count", 16), ("attention.head_count_kv", 8), ("attention.key_length", 128)];
        let mut meta: BTreeMap<_, _> = sizes.map(|(key, v)| (format!("qwen3.{key}"), MetaValue::U32(v))).into();
        meta.insert("general.architecture".into(), MetaValue::String("qwen3".into()));
        meta.extend(mtp.map(|n| ("qwen3.nextn_predict_layers".to_string(), MetaValue::U32(n))));
        let header = ModelHeader::from_bytes(&write_gguf(&meta, &[]).unwrap()).unwrap();
        FitShape::from_header_as(&header, 4096, DType::F32).unwrap().kv_cache_bytes()
    };
    assert_eq!([None, Some(27), Some(28)].map(kv), [939_524_096; 3]);
}

#[test]
fn a_hostile_delta_shape_saturates() {
    let header = |keys: &[(&str, u64)]| {
        let mut meta = BTreeMap::from([("general.architecture".to_string(), MetaValue::String("qwen35".into()))]);
        meta.extend(keys.iter().map(|&(key, v)| (format!("qwen35.{key}"), MetaValue::U64(v))));
        ModelHeader::from_bytes(&write_gguf(&meta, &[]).unwrap()).unwrap()
    };
    let huge = ["time_step_rank", "group_count", "state_size", "conv_kernel"].map(|key| (format!("ssm.{key}"), u64::MAX));
    let mut keys: Vec<(&str, u64)> = huge.iter().map(|(key, v)| (key.as_str(), *v)).collect();
    keys.push(("block_count", 4));
    let shape = FitShape::from_header(&header(&keys), CTX).unwrap();
    assert_eq!(shape.recurrent_bytes(), u64::MAX);
    assert_eq!(FitReport::from_header(&header(&keys), CTX, 1 << 40, "cpu").unwrap().max_ctx_that_fits, 0);
}
