//! What each family's header says of its experts, and each refusal by name.

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, MetaValue, TYPE_F32};

use super::*;
use crate::family::registry::{DEEPSEEK2, GLM4MOE, QWEN3MOE};
use crate::family::Family;

const N_FF: usize = 96;

/// A header with 8 experts, 2 of them used and 1 shared, and `change` over those keys.
fn header(family: &Family, change: &[(&str, MetaValue)], tensor: Option<&str>) -> ModelHeader {
    let base = [("expert_count", 8), ("expert_used_count", 2), ("expert_shared_count", 1)].map(|(key, v)| (key, MetaValue::U32(v)));
    let keys = base.iter().chain(change).map(|(key, v)| (format!("{}.{key}", family.name), v.clone()));
    let mut meta: BTreeMap<String, MetaValue> = keys.collect();
    meta.insert("general.architecture".into(), MetaValue::String(family.name.into()));
    let tensors = tensor.map(|name| TensorWrite { name: name.into(), dims: vec![1], ty: lookup_type(TYPE_F32).unwrap(), data: vec![0; 4] });
    ModelHeader::from_bytes(&write_gguf(&meta, tensors.as_slice()).unwrap()).unwrap()
}

fn parse(family: &Family, change: &[(&str, MetaValue)]) -> anyhow::Result<MoeSpec> {
    MoeSpec::parse(&header(family, change, None), family.name, &family.moe.unwrap(), N_FF)
}

fn refusal(family: &Family, key: &str, value: MetaValue) -> String {
    parse(family, &[(key, value)]).expect_err(key).to_string()
}

/// The keys of a routing neither family has by default.
fn routing_keys() -> [(&'static str, MetaValue); 5] {
    [
        ("expert_gating_func", MetaValue::U32(1)),
        ("expert_weights_norm", MetaValue::Bool(true)),
        ("expert_weights_scale", MetaValue::F32(2.5)),
        ("expert_shared_count", MetaValue::U32(3)),
        ("leading_dense_block_count", MetaValue::U32(2)),
    ]
}

#[test]
fn glm4moe_reads_its_routing_and_defaults_to_a_plain_sigmoid() {
    let default = MoeSpec {
        n_expert: 8,
        n_used: 2,
        gating: Gating::Sigmoid,
        normalise: false,
        scale: 0.0,
        bias: true,
        n_shared: 1,
        n_dense_lead: 0,
        n_ff_exp: N_FF / 2,
    };
    assert_eq!(parse(&GLM4MOE, &[]).unwrap(), default);
    assert_eq!(parse(&GLM4MOE, &[("expert_gating_func", MetaValue::U32(0))]).unwrap(), default, "0 names none");
    let given = parse(&GLM4MOE, &routing_keys()).unwrap();
    assert_eq!(given, MoeSpec { gating: Gating::Softmax, normalise: true, scale: 2.5, n_shared: 3, n_dense_lead: 2, ..default });
    assert_eq!(given.n_ff_shared(), Some(3 * N_FF / 2));
    assert_eq!([1, 2].map(|i| given.is_moe(i)), [false, true]);
}

#[test]
fn qwen3moe_routes_by_a_normalised_softmax_whatever_the_header_says() {
    let plain = parse(&QWEN3MOE, &[]).unwrap();
    assert_eq!((plain.gating, plain.normalise, plain.scale, plain.bias), (Gating::Softmax, true, 0.0, false));
    assert_eq!((plain.n_ff_shared(), plain.is_moe(0)), (None, true));
    let mut keys = routing_keys();
    keys[0].1 = MetaValue::U32(2);
    keys[1].1 = MetaValue::Bool(false);
    assert_eq!(parse(&QWEN3MOE, &keys).unwrap(), plain, "llama.cpp's graph reads none of them");
}

#[test]
fn deepseek2_names_its_gating_or_is_known_by_its_size() {
    let gating = |change: &[(&str, u32)]| {
        let change: Vec<_> = change.iter().map(|&(key, n)| (key, MetaValue::U32(n))).collect();
        parse(&DEEPSEEK2, &change).unwrap().gating
    };
    assert_eq!(gating(&[("block_count", 60)]), Gating::Softmax);
    for (blocks, mtp) in [(47, 0), (48, 0), (48, 1)] {
        let size = [("block_count", blocks), ("nextn_predict_layers", mtp), ("vocab_size", 154_880)];
        assert_eq!(gating(&size), Gating::Sigmoid, "GLM 4.7 Flash, {blocks} blocks, {mtp} of them MTP");
        assert_eq!(gating(&size[..2]), Gating::Softmax, "of another vocabulary");
        assert_eq!(gating(&[size[0], size[1], size[2], ("expert_gating_func", 1)]), Gating::Softmax, "named");
    }
    assert_eq!(gating(&[("block_count", 60), ("expert_gating_func", 2)]), Gating::Sigmoid);
    let shared = header(&DEEPSEEK2, &[("expert_shared_count", MetaValue::String("1".into()))], None);
    let err = MoeSpec::parse(&shared, "deepseek2", &DEEPSEEK2.moe.unwrap(), N_FF).unwrap_err();
    assert_eq!(err.to_string(), "missing GGUF metadata deepseek2.expert_shared_count");
}

#[test]
fn deepseek2_has_a_selection_bias_where_a_block_that_runs_has_one() {
    let blocks = [("block_count", MetaValue::U32(4)), ("nextn_predict_layers", MetaValue::U32(1))];
    let bias = |tensor| MoeSpec::parse(&header(&DEEPSEEK2, &blocks, tensor), "deepseek2", &DEEPSEEK2.moe.unwrap(), N_FF).unwrap().bias;
    assert_eq!([None, Some("blk.3.exp_probs_b.bias"), Some("blk.2.exp_probs_b.bias")].map(bias), [false, false, true]);
}

#[test]
fn a_deepseek2_without_experts_has_only_dense_blocks() {
    let of = |family: &Family, lead: u32| {
        let change = [("expert_count", MetaValue::U32(0)), ("leading_dense_block_count", MetaValue::U32(lead))];
        MoeSpec::of(&header(family, &change, None), family.name, &family.moe.unwrap(), N_FF, 3).map_err(|e| e.to_string())
    };
    assert_eq!([3, 9].map(|lead| of(&DEEPSEEK2, lead)), [Ok(None), Ok(None)]);
    assert_eq!(of(&DEEPSEEK2, 2).unwrap_err(), "deepseek2: no expert_count, though only 2 of 3 blocks are dense");
    assert!(of(&GLM4MOE, 3).unwrap_err().contains("glm4moe.expert_count 0 is not in"));
}

#[test]
fn a_width_by_layer_must_be_the_same_in_all() {
    let widths = |ns: &[u32]| ("expert_feed_forward_length", MetaValue::Array(ns.iter().copied().map(MetaValue::U32).collect()));
    assert_eq!(parse(&DEEPSEEK2, &[widths(&[24, 24, 24])]).unwrap().n_ff_exp, 24);
    let err = parse(&DEEPSEEK2, &[widths(&[24, 24, 32])]).unwrap_err().to_string();
    assert_eq!(err, "deepseek2.expert_feed_forward_length: experts of different widths by layer are not implemented");
}

#[test]
fn an_experts_width_is_the_headers_or_the_dense_width_shared_out() {
    let width = |change: &[(&str, MetaValue)]| parse(&QWEN3MOE, change).unwrap().n_ff_exp;
    assert_eq!(width(&[("expert_feed_forward_length", MetaValue::U32(24))]), 24);
    assert_eq!(width(&[("expert_used_count", MetaValue::U32(3))]), N_FF / 3);
}

#[test]
fn expert_counts_out_of_range_are_refused_by_key() {
    for family in [&QWEN3MOE, &GLM4MOE] {
        for n in [0, 1025] {
            assert!(refusal(family, "expert_count", MetaValue::U32(n)).contains(&format!("{}.expert_count {n} ", family.name)));
        }
        for n in [0, 9] {
            assert!(refusal(family, "expert_used_count", MetaValue::U32(n)).contains(&format!("expert_used_count {n} is not in 1..=8")));
        }
        let missing = refusal(family, "expert_count", MetaValue::String("8".into()));
        assert_eq!(missing, format!("missing GGUF metadata {}.expert_count", family.name));
    }
    parse(&QWEN3MOE, &[("expert_count", MetaValue::U32(1024))]).unwrap();
}

#[test]
fn a_routing_this_module_does_not_run_is_refused_by_name() {
    for family in [&QWEN3MOE, &GLM4MOE] {
        assert!(refusal(family, "expert_group_count", MetaValue::U32(2)).contains("expert_group_count=2"));
        parse(family, &[("expert_group_count", MetaValue::U32(1))]).unwrap();
    }
    for func in [3, 4] {
        assert!(refusal(&GLM4MOE, "expert_gating_func", MetaValue::U32(func)).contains(&format!("expert_gating_func={func}")));
    }
}

#[test]
fn gate_and_up_experts_in_one_tensor_are_refused_by_name() {
    let name = "blk.3.ffn_gate_up_exps.weight";
    let err = MoeSpec::parse(&header(&GLM4MOE, &[], Some(name)), "glm4moe", &GLM4MOE.moe.unwrap(), N_FF).unwrap_err();
    assert!(err.to_string().contains(name), "{err}");
}
