//! Header parsing of the dense families: defaults, the local-layer pattern, per-layer RoPE.

use std::collections::BTreeMap;

use bfi_gguf::writer::write_gguf;
use bfi_gguf::{MetaValue, ModelHeader};

use super::registry::{GEMMA3, LLAMA, PHI3};
use super::Family;
use crate::{check_header, KvShape};

fn header(arch: &str, n_layer: u32, extra: &[(&str, MetaValue)]) -> ModelHeader {
    let mut m = BTreeMap::new();
    m.insert("general.architecture".to_string(), MetaValue::String(arch.into()));
    for (k, v) in [
        ("block_count", MetaValue::U32(n_layer)),
        ("embedding_length", MetaValue::U32(64)),
        ("feed_forward_length", MetaValue::U32(128)),
        ("context_length", MetaValue::U32(2048)),
        ("attention.head_count", MetaValue::U32(4)),
        ("attention.head_count_kv", MetaValue::U32(2)),
    ] {
        m.insert(format!("{arch}.{k}"), v);
    }
    for (k, v) in extra {
        m.insert(format!("{arch}.{k}"), v.clone());
    }
    ModelHeader::from_bytes(&write_gguf(&m, &[]).unwrap()).unwrap()
}

fn parse(f: &Family, h: &ModelHeader) -> super::FamilyConfig {
    f.parse(h).unwrap()
}

#[test]
fn llama_defaults_rope_base_to_10000_and_head_dim_to_embd_over_heads() {
    let c = parse(&LLAMA, &header("llama", 2, &[]));
    assert_eq!(c.base.rope_freq_base, 10_000.0, "not qwen's 1e6");
    assert_eq!((c.base.head_dim, c.base.n_head_kv, c.base.n_rot), (16, 2, 16));
    assert_eq!((c.window, c.local.clone()), (None, vec![false, false]));
    let r = c.rope(&LLAMA, 0);
    assert!(!r.neox, "llama is RoPE NORM");
    assert_eq!((r.freq_base, r.freq_scale), (10_000.0, 1.0));
    let given = parse(&LLAMA, &header("llama", 1, &[("rope.freq_base", MetaValue::F32(100_000.0))]));
    assert_eq!(given.base.rope_freq_base, 100_000.0, "a header value wins");
}

#[test]
fn gemma3_has_five_local_layers_per_global_with_their_own_rope_base() {
    let h = header(
        "gemma3",
        12,
        &[
            ("attention.sliding_window", MetaValue::U32(512)),
            ("rope.freq_base", MetaValue::F32(1_000_000.0)),
            ("rope.scaling.factor", MetaValue::F32(8.0)),
        ],
    );
    let c = parse(&GEMMA3, &h);
    assert_eq!(c.window, Some(512));
    let globals: Vec<usize> = (0..12).filter(|&i| !c.local[i]).collect();
    assert_eq!(globals, [5, 11], "llama.cpp set_swa_pattern(6)");
    assert_eq!((c.window_of(0), c.window_of(5)), (Some(512), None));
    let (local, global) = (c.rope(&GEMMA3, 0), c.rope(&GEMMA3, 5));
    assert_eq!((local.freq_base, local.freq_scale), (10_000.0, 1.0));
    assert_eq!((global.freq_base, global.freq_scale), (1_000_000.0, 0.125));
    assert!(local.neox && global.neox);
}

#[test]
fn gemma3_without_a_window_key_is_all_global() {
    let c = parse(&GEMMA3, &header("gemma3", 6, &[]));
    assert_eq!(c.window, None);
    assert!(c.local.iter().all(|l| !l));
}

#[test]
fn phi3_ignores_its_sliding_window_like_llama_cpp() {
    let c = parse(&PHI3, &header("phi3", 2, &[("attention.sliding_window", MetaValue::U32(2047))]));
    assert_eq!((c.window, c.window_of(0)), (None, None));
    assert!(c.rope(&PHI3, 1).neox);
}

#[test]
fn a_header_check_is_the_parse_of_the_architecture_it_names() {
    for arch in ["llama", "gemma3", "phi3", "qwen3"] {
        let shape = check_header(&header(arch, 3, &[])).unwrap();
        assert_eq!(shape, KvShape { n_layer: 3, n_head_kv: 2, head_dim: 16, values: Default::default(), trained_ctx: 2048 }, "{arch}");
        let moe = check_header(&header(arch, 3, &[("expert_count", MetaValue::U32(8))])).unwrap_err();
        assert!(moe.to_string().contains("expert_count=8"), "{moe}");
    }
    let unknown = check_header(&header("not_a_model", 3, &[])).unwrap_err().to_string();
    assert!(unknown.starts_with("unsupported architecture 'not_a_model'; registered: ["), "{unknown}");
}

#[test]
fn a_moe_header_is_refused() {
    let err = LLAMA.parse(&header("llama", 1, &[("expert_count", MetaValue::U32(8))])).err().unwrap().to_string();
    assert!(err.contains("expert_count=8"), "{err}");
}

#[test]
fn regression_gemma3_27b_scales_q_by_head_dim_over_embd_per_head() {
    // regression: attention scaled every family by 1/√head_dim; llama.cpp's gemma3 27B
    // (62 layers) uses 1/√(n_embd/n_head). Here n_embd/n_head = 64/4 = 16, head_dim 8.
    let key = [("attention.key_length", MetaValue::U32(8)), ("attention.value_length", MetaValue::U32(8))];
    let c = parse(&GEMMA3, &header("gemma3", 62, &key));
    assert_eq!(c.base.head_dim, 8);
    assert_eq!(c.q_scale, Some(8f32.sqrt() / 16f32.sqrt()));
}

#[test]
fn regression_other_gemma3_sizes_and_families_leave_q_untouched() {
    // regression: the 27B scale must not reach the sizes llama.cpp runs at 1/√head_dim
    // (270M/1B/4B/12B, whose n_embd/n_head also differs from head_dim), nor a 62-layer
    // model whose ratio equals head_dim, nor another family.
    let key = [("attention.key_length", MetaValue::U32(8)), ("attention.value_length", MetaValue::U32(8))];
    assert_eq!(parse(&GEMMA3, &header("gemma3", 18, &key)).q_scale, None);
    assert_eq!(parse(&GEMMA3, &header("gemma3", 62, &[])).q_scale, None, "head_dim = 64/4");
    assert_eq!(parse(&LLAMA, &header("llama", 62, &key)).q_scale, None);
    assert_eq!(parse(&PHI3, &header("phi3", 62, &key)).q_scale, None);
}

#[test]
fn regression_gemma3_local_rope_base_comes_from_the_header() {
    // regression: `rope.freq_base_swa` was ignored; the local layers always ran at 10 000.
    let window = ("attention.sliding_window", MetaValue::U32(512));
    let given = parse(&GEMMA3, &header("gemma3", 6, &[window.clone(), ("rope.freq_base_swa", MetaValue::F32(20_000.0))]));
    assert_eq!(given.rope(&GEMMA3, 0).freq_base, 20_000.0);
    assert_eq!(given.rope(&GEMMA3, 5).freq_base, 1_000_000.0, "the global layer keeps its own");
    assert_eq!(parse(&GEMMA3, &header("gemma3", 6, &[window])).rope(&GEMMA3, 0).freq_base, 10_000.0);
}

#[test]
fn regression_gemma3_sliding_window_pattern_comes_from_the_header() {
    // regression: `attention.sliding_window_pattern` was ignored; every 6th layer was
    // global whatever the header said.
    let local = |pattern: MetaValue| {
        let extra = [("attention.sliding_window", MetaValue::U32(512)), ("attention.sliding_window_pattern", pattern)];
        parse(&GEMMA3, &header("gemma3", 4, &extra)).local
    };
    assert_eq!(local(MetaValue::U32(2)), [true, false, true, false]);
    assert_eq!(local(MetaValue::U32(1)), [false; 4]);
    assert_eq!(local(MetaValue::U32(0)), [true; 4]);
    let flags = [false, true, true, false];
    assert_eq!(local(MetaValue::Array(flags.map(MetaValue::Bool).to_vec())), flags);
}

#[test]
fn regression_final_logit_softcapping_is_read() {
    // regression: the key was ignored. Absent or 0 = no cap.
    let cap = |extra: &[(&str, MetaValue)]| parse(&GEMMA3, &header("gemma3", 1, extra)).logit_softcap;
    assert_eq!(cap(&[("final_logit_softcapping", MetaValue::F32(30.0))]), Some(30.0));
    assert_eq!(cap(&[("final_logit_softcapping", MetaValue::F32(0.0))]), None);
    assert_eq!(cap(&[]), None);
}
