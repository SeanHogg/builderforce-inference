//! What each family's header says of its experts, and each refusal by name.

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, MetaValue, TYPE_F32};

use super::*;
use crate::family::registry::{GLM4MOE, QWEN3MOE};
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
