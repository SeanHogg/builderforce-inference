//! An adapter over a base whose converter reorders or fuses matrices gives the matrix that
//! converting the merged checkpoint gives.

use std::collections::BTreeMap;

use bfi_gguf::writer::write_gguf;
use bfi_gguf::{TensorInfo, TYPE_F32};

use super::*;
use crate::lora::{write_f32_tensors, LoraConfig};
use crate::test_fixtures::pattern;

const N_IN: usize = 24;

/// What a loader needs of any header: one block, 2 heads of 4 values, 1 of them K/V.
const HEADS: [(&str, u32); 7] = [
    ("block_count", 1),
    ("embedding_length", N_IN as u32),
    ("feed_forward_length", 32),
    ("context_length", 16),
    ("attention.head_count", 2),
    ("attention.head_count_kv", 1),
    ("attention.key_length", 4),
];

/// A header of `arch` with [`HEADS`], `keys` and F32 matrices `(stem in blk.0, columns, rows)`.
fn header(arch: &str, keys: &[(&str, u32)], tensors: &[(&str, usize, usize)]) -> ModelHeader {
    let mut meta = BTreeMap::from([("general.architecture".to_string(), MetaValue::String(arch.into()))]);
    meta.extend(HEADS.iter().chain(keys).map(|(k, v)| (format!("{arch}.{k}"), MetaValue::U32(*v))));
    let mut header = ModelHeader::from_bytes(&write_gguf(&meta, &[]).unwrap()).unwrap();
    header.tensors = tensors
        .iter()
        .map(|&(stem, n_in, rows)| TensorInfo { name: format!("blk.0.{stem}.weight"), dims: vec![n_in as u64, rows as u64], ggml_type: TYPE_F32, offset: 0 })
        .collect();
    header
}

/// A rank-2 adapter, of scale 1, on layer 0's `(module, columns, rows)`.
fn adapter(modules: &[(&str, usize, usize)]) -> LoraAdapter {
    let named: Vec<(String, Vec<usize>, Vec<f32>)> = modules
        .iter()
        .enumerate()
        .flat_map(|(i, &(module, n_in, rows))| {
            let key = |half: &str| format!("base_model.model.model.layers.0.{module}.lora_{half}.weight");
            [(key("A"), vec![2, n_in], pattern(2 * n_in, 10 + i)), (key("B"), vec![rows, 2], pattern(2 * rows, 20 + i))]
        })
        .collect();
    let tensors: Vec<_> = named.iter().map(|(k, shape, data)| (k.as_str(), shape.clone(), data.clone())).collect();
    let config = LoraConfig { r: 2, alpha: 2.0, rslora: false, target_modules: None, base_model: None };
    LoraAdapter::from_parts(config, &write_f32_tensors(&tensors)).unwrap()
}

/// `w` with `adapter`'s delta to `blk.0.{stem}`.
fn merged(adapter: &LoraAdapter, stem: &str, mut w: Vec<f32>) -> Vec<f32> {
    adapter.delta_for(&format!("blk.0.{stem}.weight")).expect("a target").merge_into(&mut w, adapter.scale());
    w
}

/// `w`'s rows of `n_in`, the new row `i` being the old row `from[i]`.
fn rows(w: &[f32], n_in: usize, from: &[usize]) -> Vec<f32> {
    from.iter().flat_map(|&r| w[r * n_in..(r + 1) * n_in].to_vec()).collect()
}

#[test]
fn regression_a_llama_adapter_follows_the_converters_rotary_rows() {
    // regression: only qwen3 and qwen35, whose rows are not reordered, took adapters.
    // 2 heads of 8 rows, 1 K/V head. The converter: reshape(heads, 2, d/2).swapaxes(1, 2).
    let head = [0, 4, 1, 5, 2, 6, 3, 7];
    let q: Vec<usize> = head.iter().copied().chain(head.map(|r| r + 8)).collect();
    let base = header("llama", &[("attention.head_count", 2), ("attention.head_count_kv", 1)], &[("attn_q", N_IN, 16), ("attn_k", N_IN, 8), ("attn_v", N_IN, 8)]);
    let adapter = adapter(&[("self_attn.q_proj", N_IN, 16), ("self_attn.k_proj", N_IN, 8), ("self_attn.v_proj", N_IN, 8)]);
    let stored = adapter.stored_in(&base).unwrap();
    for (stem, order) in [("attn_q", &q[..]), ("attn_k", &head[..]), ("attn_v", &[0, 1, 2, 3, 4, 5, 6, 7][..])] {
        let w = pattern(order.len() * N_IN, 1);
        let before = rows(&merged(&adapter, stem, w.clone()), N_IN, order);
        assert_eq!(merged(&stored, stem, rows(&w, N_IN, order)), before, "{stem}");
    }
}

/// qwen35's delta layer: 2 K heads, 4 V heads, 2 wide. The converter puts the V heads of
/// the K heads (0, 1), (2, 3) in the order 0, 2, 1, 3.
const DELTA: [(&str, u32); 5] =
    [("ssm.group_count", 2), ("ssm.time_step_rank", 4), ("ssm.state_size", 2), ("ssm.conv_kernel", 4), ("ssm.inner_size", 8)];
/// Every layer a full-attention one.
const FULL: (&str, u32) = ("full_attention_interval", 1);
const V_ORDER: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

fn delta_adapter() -> LoraAdapter {
    adapter(&[
        ("linear_attn.in_proj_qkv", N_IN, 16),
        ("linear_attn.in_proj_z", N_IN, 8),
        ("linear_attn.in_proj_b", N_IN, 4),
        ("linear_attn.in_proj_a", N_IN, 4),
        ("linear_attn.out_proj", 8, N_IN),
    ])
}

#[test]
fn regression_a_qwen35_adapter_follows_the_converters_v_heads() {
    // regression: a target in a delta layer was refused.
    let tensors = [("attn_qkv", N_IN, 16), ("attn_gate", N_IN, 8), ("ssm_beta", N_IN, 4), ("ssm_alpha", N_IN, 4), ("ssm_out", 8, N_IN)];
    let adapter = delta_adapter();
    let stored = adapter.stored_in(&header("qwen35", &DELTA, &tensors)).unwrap();
    let qkv: Vec<usize> = (0..8).chain(V_ORDER.map(|r| r + 8)).collect();
    for (stem, order) in [("attn_qkv", &qkv[..]), ("attn_gate", &V_ORDER[..]), ("ssm_beta", &[0, 2, 1, 3][..]), ("ssm_alpha", &[0, 2, 1, 3][..])] {
        let w = pattern(order.len() * N_IN, 1);
        let before = rows(&merged(&adapter, stem, w.clone()), N_IN, order);
        assert_eq!(merged(&stored, stem, rows(&w, N_IN, order)), before, "{stem}");
    }
    // The V heads are the output projection's columns.
    let columns = |w: &[f32]| w.chunks(8).flat_map(|row| V_ORDER.map(|c| row[c])).collect::<Vec<_>>();
    let w = pattern(8 * N_IN, 1);
    assert_eq!(merged(&stored, "ssm_out", columns(&w)), columns(&merged(&adapter, "ssm_out", w)));
    // As many V heads as K heads: nothing to reorder.
    let same = header("qwen35", &[("ssm.group_count", 4), DELTA[1], DELTA[2]], &tensors);
    assert_eq!(adapter.stored_in(&same).unwrap().as_ref().delta_for("blk.0.attn_gate.weight"), adapter.delta_for("blk.0.attn_gate.weight"));
}

#[test]
fn regression_an_adapter_changes_its_rows_of_a_fused_matrix() {
    // regression: a target the converter had fused with another was a missing tensor.
    let split = header("qwen35", &DELTA, &[("attn_qkv", N_IN, 16), ("attn_gate", N_IN, 8), ("ssm_beta", N_IN, 4), ("ssm_alpha", N_IN, 4), ("ssm_out", 8, N_IN)]);
    let fused = header("qwen35", &DELTA, &[("attn_qkv_gate", N_IN, 24), ("ssm_beta_alpha", N_IN, 8), ("ssm_out", 8, N_IN)]);
    let adapter = delta_adapter();
    let (apart, together) = (adapter.stored_in(&split).unwrap(), adapter.stored_in(&fused).unwrap());
    assert_eq!(together.len(), 3);
    for (whole, first, n, second, m) in [("attn_qkv_gate", "attn_qkv", 16, "attn_gate", 8), ("ssm_beta_alpha", "ssm_beta", 4, "ssm_alpha", 4)] {
        let w = pattern((n + m) * N_IN, 1);
        let want = [merged(&apart, first, w[..n * N_IN].to_vec()), merged(&apart, second, w[n * N_IN..].to_vec())].concat();
        assert_eq!(merged(&together, whole, w), want, "{whole}");
    }
    // Every F32 weight is already f32, whichever way the base stores it.
    assert_eq!((adapter.extra_bytes(&split), adapter.extra_bytes(&fused)), (0, 0));
    assert_eq!(adapter.extra_bytes_as(&fused, 8), 4 * (24 * 24 + 8 * 24 + 8 * 24), "each matrix once");

    // The gate alone, and K and V of a fused full-attention layer.
    let gate = self::adapter(&[("linear_attn.in_proj_z", N_IN, 8)]);
    let w = pattern(24 * N_IN, 1);
    let got = merged(&gate.stored_in(&fused).unwrap(), "attn_qkv_gate", w.clone());
    assert_eq!(got[..16 * N_IN], w[..16 * N_IN]);
    assert_eq!(got[16 * N_IN..], merged(&gate.stored_in(&split).unwrap(), "attn_gate", w[16 * N_IN..].to_vec()));
    let full = header("qwen35", &[FULL], &[("attn_qkv", N_IN, 24)]);
    let kv = self::adapter(&[("self_attn.k_proj", N_IN, 4), ("self_attn.v_proj", N_IN, 4)]);
    let got = merged(&kv.stored_in(&full).unwrap(), "attn_qkv", w.clone());
    let want = [w[..16 * N_IN].to_vec(), merged(&kv, "attn_k", w[16 * N_IN..20 * N_IN].to_vec()), merged(&kv, "attn_v", w[20 * N_IN..].to_vec())].concat();
    assert_eq!(got, want);

    // A part that cannot be in the matrix.
    let wide = self::adapter(&[("linear_attn.in_proj_z", N_IN, 32)]).stored_in(&fused).unwrap_err();
    assert!(matches!(&wide, LoraError::ShapeMismatch { tensor, base_out: 8, adapter_out: 32, .. } if tensor == "blk.0.attn_gate.weight"), "{wide}");
}

#[test]
fn regression_a_matrix_and_its_part_are_not_both_changed() {
    // regression: the whole's delta replaced the part's.
    let base = header("phi3", &[], &[("attn_qkv", N_IN, 16)]);
    let q = ("self_attn.q_proj", N_IN, 8);
    assert_eq!(adapter(&[q]).stored_in(&base).unwrap().targets().collect::<Vec<_>>(), ["blk.0.attn_qkv.weight"]);
    let both = adapter(&[q, ("self_attn.qkv_proj", N_IN, 16)]).stored_in(&base).unwrap_err();
    assert!(matches!(&both, LoraError::Malformed(m) if m.contains("q_proj") && m.contains("qkv_proj")), "{both}");
}

#[test]
fn regression_heads_without_rows_reorder_nothing() {
    // regression: it went through every head the header names, for no rows.
    let base = header("llama", &[("attention.head_count", 64)], &[("attn_q", N_IN, 16)]);
    assert_eq!(REORDERED[0].sources(&base, 16), None);
}

#[test]
fn regression_phi3s_fused_modules_are_its_tensors() {
    let base = header("phi3", &[], &[("attn_qkv", N_IN, 40), ("ffn_up", N_IN, 64), ("ffn_down", 32, N_IN)]);
    let adapter = adapter(&[("self_attn.qkv_proj", N_IN, 40), ("mlp.gate_up_proj", N_IN, 64), ("mlp.down_proj", 32, N_IN)]);
    assert!(matches!(adapter.stored_in(&base).unwrap(), Cow::Borrowed(_)), "nothing to reorder");
}

#[test]
fn regression_modules_by_full_path_and_another_towers_layers() {
    let config = |module: &str| LoraConfig::from_value(&serde_json::json!({ "r": 2, "target_modules": [module] }));
    config("model.language_model.layers.3.linear_attn.in_proj_qkv").unwrap();
    config("in_proj_z").unwrap();
    assert!(config("model.layers.3.my_self_attn.q_projection").is_err());
    let key = |tower: &str| crate::lora::parse_key(&format!("base_model.model.{tower}.layers.0.self_attn.q_proj.lora_A.weight"));
    assert_eq!(key("model.language_model").unwrap().tensor, "blk.0.attn_q.weight");
    assert!(matches!(key("vision_tower.vision_model.encoder"), Err(LoraError::UnsupportedTarget { .. })));
}
