//! Which tensors are cut by head, and what an older file's one tensor for both is cut into.

use std::collections::BTreeMap;

use bfi_core::{CpuBackend, DType};
use bfi_gguf::writer::TensorWrite;
use bfi_gguf::{lookup_type, synthetic_blocks, TYPE_Q4_K, TYPE_Q8_0};

use super::*;
use crate::rope_scaling::tests::gguf;

const SPEC: LatentSpec =
    LatentSpec { n_embd: 6, n_head: 2, q_rank: None, kv_rank: 32, n_rot: 2, n_plain: 3, n_value: 5, q_scale: 1.0, block_tokens: 8 };

/// A layer's tensors: zeros of the right shapes, and `stacks`.
fn load(stacks: Vec<(&str, Tensor)>) -> anyhow::Result<LatentAttn> {
    let shapes = [
        ("attn_norm", vec![6]),
        ("attn_q", vec![2 * 5, 6]),
        ("attn_kv_a_mqa", vec![34, 6]),
        ("attn_kv_a_norm", vec![32]),
        ("attn_output", vec![6, 2 * 5]),
    ];
    let zeros = shapes.into_iter().map(|(name, shape)| (name, tutil::zeros_f32(shape)));
    let mut tensors: BTreeMap<String, Tensor> = zeros.chain(stacks).map(|(name, t)| (format!("blk.4.{name}.weight"), t)).collect();
    LatentAttn::load(SPEC, 4, &CpuBackend, &mut |_, name| Ok(tensors.remove(name)))
}

/// Why `stacks` do not load.
fn refusal(stacks: Vec<(&str, Tensor)>) -> String {
    format!("{:#}", load(stacks).err().expect("a refusal"))
}

/// A Q8_0 tensor of `shape`, whose rows are 32 values.
fn packed(shape: &[usize]) -> Tensor {
    let blocks = shape.iter().product::<usize>() / 32;
    CpuBackend.upload_table(shape, DType::Q8_0, &synthetic_blocks(TYPE_Q8_0, blocks, 3).unwrap()).unwrap()
}

#[test]
fn only_the_matrices_of_the_heads_are_cut() {
    for name in ["blk.0.attn_k_b.weight", "blk.60.attn_v_b.weight", "blk.3.attn_kv_b.weight"] {
        assert!(is_stack(name), "{name}");
    }
    for name in ["blk.0.attn_q_b.weight", "blk.0.attn_kv_a_mqa.weight", "blk.0.attn_k_b.bias", "attn_k_b.weight", "blk.0.xattn_k_b.weight"] {
        assert!(!is_stack(name), "{name}");
    }
}

#[test]
fn an_older_files_tensor_gives_each_heads_key_rows_transposed_and_value_rows_as_they_are() {
    let both = packed(&[16, 32]);
    let (values, bytes) = (CpuBackend.dequant(&both).unwrap(), both.packed_bytes().unwrap().to_vec());
    let values = tutil::as_f32(&values).unwrap().to_vec();
    let layer = load(vec![("attn_kv_b", both)]).unwrap();
    assert!(layer.converted);
    assert_eq!((layer.k_b.len(), layer.v_b.len()), (2, 2));
    for head in 0..2 {
        let first = head * (3 + 5);
        let (k, v) = (&layer.k_b[head], &layer.v_b[head]);
        assert_eq!((k.shape.as_slice(), k.dtype), (&[32, 3][..], DType::F32));
        for (at, got) in tutil::as_f32(k).unwrap().iter().enumerate() {
            assert_eq!(got.to_bits(), values[(first + at % 3) * 32 + at / 3].to_bits(), "head {head} at {at}");
        }
        assert_eq!((v.shape.as_slice(), v.dtype), (&[5, 32][..], DType::Q8_0));
        assert_eq!(v.packed_bytes().unwrap(), &bytes[(first + 3) * 34..(first + 8) * 34], "head {head}");
    }
}

#[test]
fn what_an_older_file_has_widened_is_known_from_its_header() {
    let v3 = LatentSpec { n_embd: 7168, n_head: 128, kv_rank: 512, n_rot: 64, n_plain: 128, n_value: 128, ..SPEC };
    let ty = lookup_type(TYPE_Q4_K).unwrap();
    let tensor = |layer: usize, part: &str, rows: u64| {
        let data = vec![0; ty.bytes_for_elems(512 * rows).unwrap() as usize];
        TensorWrite { name: format!("blk.{layer}.{part}.weight"), dims: vec![512, rows], ty, data }
    };
    // Layer 2 has a matrix of its own beside the one for both, and layer 3 does not run.
    let file = gguf("deepseek2", &[], &[0, 1, 2, 3].map(|i| tensor(i, KV_B, 128 * 256)).into_iter().chain([tensor(2, K_B, 1)]).collect::<Vec<_>>());
    let widened = |n_layer| widened_bytes(file.header(), &v3, n_layer).unwrap();
    // 128 rows a head of 512 numbers: 288 bytes each in the file.
    let layer = 128 * 128 * (512 * 4 - 288);
    assert_eq!([0, 1, 2, 3].map(widened), [0, layer, 2 * layer, 2 * layer]);
    assert_eq!(61 * layer, 1_758_986_240, "DeepSeek V3's");
}

#[test]
fn a_newer_files_tensors_are_cut_as_they_are() {
    let (k_b, v_b) = (tutil::f32_tensor(vec![2, 32, 3], (0..192).map(|i| i as f32).collect()), packed(&[2, 5, 32]));
    let bytes = v_b.packed_bytes().unwrap().to_vec();
    let layer = load(vec![("attn_k_b", k_b), ("attn_v_b", v_b)]).unwrap();
    assert!(!layer.converted);
    for head in 0..2 {
        assert_eq!(layer.k_b[head].shape, [32, 3]);
        assert_eq!(tutil::as_f32(&layer.k_b[head]).unwrap()[0], 96.0 * head as f32);
        assert_eq!(layer.v_b[head].packed_bytes().unwrap(), &bytes[head * 5 * 34..(head + 1) * 5 * 34]);
    }
}

#[test]
fn a_stack_of_another_shape_is_refused_by_name() {
    let zeros = |shape: &[usize]| tutil::zeros_f32(shape.to_vec());
    let err = refusal(vec![("attn_k_b", zeros(&[2, 3, 32])), ("attn_v_b", zeros(&[2, 5, 32]))]);
    assert_eq!(err, "blk.4.attn_k_b: shape [2, 3, 32] != expected [2, 32, 3]");
    let err = refusal(vec![("attn_k_b", zeros(&[2, 32, 3])), ("attn_v_b", zeros(&[3, 5, 32]))]);
    assert_eq!(err, "blk.4.attn_v_b: shape [3, 5, 32] != expected [2, 5, 32]");
    let err = refusal(vec![("attn_kv_b", zeros(&[15, 32]))]);
    assert_eq!(err, "blk.4.attn_kv_b shape [15, 32] != expected in=32 out=16");
    assert_eq!(refusal(vec![]), "missing tensor blk.4.attn_k_b.weight (nor is there an attn_kv_b)");
    let err = refusal(vec![("attn_k_b", zeros(&[2, 32, 3]))]);
    assert_eq!(err, "missing tensor blk.4.attn_v_b.weight");
}
