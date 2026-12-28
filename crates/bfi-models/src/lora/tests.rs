//! LoRA: the merge math, the name table, the config refusals, the base checks, and the
//! merge through the one weight seam (file and stream loaders alike).

use std::collections::BTreeMap;
use std::sync::Arc;

use bfi_core::{Backend, CpuBackend, DType};
use bfi_gguf::writer::write_gguf;
use bfi_gguf::{synthetic_blocks, GgufFile, MetaValue, ModelHeader, TYPE_F32, TYPE_Q8_0};
use serde_json::json;

use super::*;
use crate::test_fixtures::{bonsai_toy, bonsai_toy_f32, pattern};
use crate::weights::adapted_weight;
use crate::{load_model, load_model_with, SeqState};

const Q_KEY_A: &str = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight";
const Q_KEY_B: &str = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight";

fn config(r: usize, alpha: f32) -> LoraConfig {
    LoraConfig { r, alpha, rslora: false, target_modules: None, base_model: None }
}

/// An adapter on layer 0's `q_proj`: `a` is `[r, n_in]`, `b` is `[n_out, r]`.
fn q_adapter(r: usize, alpha: f32, (n_out, n_in): (usize, usize), a: Vec<f32>, b: Vec<f32>) -> LoraAdapter {
    let bytes = write_f32_tensors(&[(Q_KEY_A, vec![r, n_in], a), (Q_KEY_B, vec![n_out, r], b)]);
    LoraAdapter::from_parts(config(r, alpha), &bytes).unwrap()
}

/// `w + scale · B @ A`, written out by hand.
fn naive_merge(w: &[f32], (n_out, n_in, r): (usize, usize, usize), a: &[f32], b: &[f32], scale: f32) -> Vec<f32> {
    let mut out = w.to_vec();
    for o in 0..n_out {
        for i in 0..n_in {
            let d: f32 = (0..r).map(|k| b[o * r + k] * a[k * n_in + i]).sum();
            if scale * d != 0.0 {
                out[o * n_in + i] += scale * d;
            }
        }
    }
    out
}

fn toy_file(bytes: Vec<u8>) -> GgufFile {
    GgufFile::from_bytes("toy.gguf", bytes).unwrap()
}

fn cpu() -> Arc<dyn Backend> {
    Arc::new(CpuBackend)
}

fn logits(file: &GgufFile, adapter: Option<&LoraAdapter>) -> Vec<f32> {
    let model = load_model_with(file, cpu(), adapter).unwrap();
    let mut state = SeqState::allocate(&model.state_layout());
    model.forward(&[1, 2, 3], &[0, 1, 2], &mut state).unwrap().values
}

#[test]
fn golden_merge_is_w_plus_alpha_over_r_times_b_at_a() {
    // A = [[1,0,2],[0,1,0]], B = [[1,2],[3,0]] → B@A = [[1,2,2],[3,0,6]]; alpha/r = 4/2 = 2.
    let pair = LoraPair { rank: 2, n_in: 3, n_out: 2, a: vec![1., 0., 2., 0., 1., 0.], b: vec![1., 2., 3., 0.] };
    let mut w = vec![1., 2., 3., 4., 5., 6.];
    pair.merge_into(&mut w, config(2, 4.0).scale());
    assert_eq!(w, vec![3., 6., 7., 10., 5., 18.]);
}

#[test]
fn scale_is_alpha_over_r_or_alpha_over_sqrt_r_with_rslora() {
    assert_eq!(config(8, 16.0).scale(), 2.0);
    assert_eq!(LoraConfig { rslora: true, ..config(4, 16.0) }.scale(), 8.0);
    let parsed = LoraConfig::from_value(&json!({ "r": 8, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"] })).unwrap();
    assert_eq!((parsed.r, parsed.scale()), (8, 4.0));
    assert_eq!(parsed.target_modules, Some(vec!["q_proj".to_string(), "v_proj".to_string()]));
    let no_alpha = LoraConfig::from_value(&json!({ "r": 4 })).unwrap();
    assert_eq!(no_alpha.scale(), 1.0, "PEFT's default lora_alpha is r");
}

#[test]
fn peft_keys_map_to_bfi_tensors_through_the_table() {
    let key = |k: &str| parse_key(k).unwrap();
    assert_eq!(key(Q_KEY_A), TargetKey { tensor: "blk.0.attn_q.weight".into(), half: Half::A });
    assert_eq!(
        key("base_model.model.model.layers.12.mlp.down_proj.lora_B.weight"),
        TargetKey { tensor: "blk.12.ffn_down.weight".into(), half: Half::B }
    );
    assert_eq!(key("model.layers.3.self_attn.o_proj.lora_A.default.weight").tensor, "blk.3.attn_output.weight");
    for row in MODULE_TABLE {
        let k = format!("model.layers.1.{}.lora_A.weight", row.peft);
        assert_eq!(key(&k).tensor, format!("blk.1.{}.weight", row.gguf));
    }
    assert!(matches!(
        parse_key("base_model.model.lm_head.lora_A.weight"),
        Err(LoraError::UnsupportedTarget { module, .. }) if module == "lm_head"
    ));
    assert!(matches!(
        parse_key("base_model.model.model.layers.0.self_attn.rotary.lora_A.weight"),
        Err(LoraError::UnsupportedTarget { .. })
    ));
    assert!(matches!(parse_key("base_model.model.model.embed_tokens.lora_embedding_A"), Err(LoraError::UnsupportedTarget { .. })));
    assert_eq!(module_row("q_proj").map(|r| r.gguf), Some("attn_q"), "short target_modules names resolve");
}

#[test]
fn config_refuses_what_bfi_cannot_apply() {
    let refused = |v: serde_json::Value| LoraConfig::from_value(&v).unwrap_err();
    assert!(matches!(refused(json!({ "r": 8, "use_dora": true })), LoraError::UnsupportedOption(_)));
    assert!(matches!(refused(json!({ "r": 8, "fan_in_fan_out": true })), LoraError::UnsupportedOption(_)));
    assert!(matches!(refused(json!({ "r": 8, "bias": "all" })), LoraError::UnsupportedOption(_)));
    assert!(matches!(refused(json!({ "r": 8, "rank_pattern": { "q_proj": 4 } })), LoraError::UnsupportedOption(_)));
    assert!(matches!(refused(json!({ "r": 8, "peft_type": "IA3" })), LoraError::UnsupportedOption(_)));
    assert!(matches!(refused(json!({ "r": 8, "modules_to_save": ["lm_head"] })), LoraError::UnsupportedOption(_)));
    assert!(matches!(refused(json!({ "r": 8, "target_modules": ["lm_head"] })), LoraError::UnsupportedTarget { .. }));
    assert!(matches!(refused(json!({ "lora_alpha": 8 })), LoraError::Malformed(_)), "r is required");
    assert!(matches!(refused(json!([1])), LoraError::ConfigInvalid(_)), "adapter_config_invalid, as the TS hosts code it");
    assert!(matches!(LoraConfig::from_json_bytes(b"{not json"), Err(LoraError::ConfigInvalid(_))));
    // What PEFT writes by default is accepted.
    LoraConfig::from_value(&json!({
        "peft_type": "LORA", "r": 8, "lora_alpha": 16, "bias": "none", "use_dora": false,
        "fan_in_fan_out": false, "rank_pattern": {}, "alpha_pattern": {}, "modules_to_save": null,
        "target_modules": "all-linear", "base_model_name_or_path": "Qwen/Qwen3-0.6B"
    }))
    .unwrap();
}

#[test]
fn rank_and_pairing_are_checked_when_the_adapter_is_read() {
    let bytes = write_f32_tensors(&[(Q_KEY_A, vec![3, 4], vec![0.0; 12]), (Q_KEY_B, vec![2, 3], vec![0.0; 6])]);
    assert!(matches!(
        LoraAdapter::from_parts(config(2, 2.0), &bytes),
        Err(LoraError::RankMismatch { expected: 2, got: 3, .. })
    ));
    let lonely = write_f32_tensors(&[(Q_KEY_A, vec![2, 4], vec![0.0; 8])]);
    assert!(matches!(LoraAdapter::from_parts(config(2, 2.0), &lonely), Err(LoraError::Malformed(_))));
    assert!(matches!(LoraAdapter::from_parts(config(2, 2.0), &write_f32_tensors(&[])), Err(LoraError::Malformed(_))));
    assert!(matches!(LoraAdapter::from_parts(config(2, 2.0), &[1, 2, 3]), Err(LoraError::Malformed(_))));
}

#[test]
fn safetensors_round_trip_and_read_f16_and_bf16() {
    let bytes = write_f32_tensors(&[("x", vec![2], vec![1.5, -2.0])]);
    assert_eq!(read_tensors(&bytes).unwrap()["x"], StTensor { shape: vec![2], data: vec![1.5, -2.0] });
    let header = br#"{"h":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]},"__metadata__":{"format":"pt"}}"#;
    let mut st = (header.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(header);
    st.extend_from_slice(&bfi_gguf::f32_to_f16(0.5).to_le_bytes());
    st.extend_from_slice(&bfi_gguf::f32_to_bf16(-3.0).to_le_bytes());
    let t = read_tensors(&st).unwrap();
    assert_eq!((t["h"].data[0], t["b"].data[0]), (0.5, -3.0));
    assert_eq!(t.len(), 2, "__metadata__ is not a tensor");
}

#[test]
fn regression_a_shape_whose_byte_length_overflows_is_malformed_not_a_panic() {
    let st = |header: &str| {
        let mut st = (header.len() as u64).to_le_bytes().to_vec();
        st.extend_from_slice(header.as_bytes());
        st
    };
    let huge = st(r#"{"x":{"dtype":"F32","shape":[4294967296,4294967296,16],"data_offsets":[0,0]}}"#);
    let err = read_tensors(&huge).unwrap_err();
    assert!(matches!(&err, LoraError::Malformed(m) if m.contains("overflows")), "{err}");
    // Elements fit, bytes (x4) do not.
    let wide = st(&format!(r#"{{"x":{{"dtype":"F32","shape":[{}],"data_offsets":[0,0]}}}}"#, usize::MAX / 2));
    assert!(matches!(read_tensors(&wide), Err(LoraError::Malformed(m)) if m.contains("overflows")));
}

/// A one-tensor header: `blk.0.attn_q.weight` as `[n_out, n_in]` F32 under `arch`.
fn q_only_header(arch: &str, (n_out, n_in): (u64, u64)) -> ModelHeader {
    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".to_string(), MetaValue::String(arch.into()));
    let mut header = ModelHeader::from_bytes(&write_gguf(&meta, &[]).unwrap()).unwrap();
    header.tensors.push(bfi_gguf::TensorInfo { name: "blk.0.attn_q.weight".into(), dims: vec![n_in, n_out], ggml_type: TYPE_F32, offset: 0 });
    header
}

#[test]
fn a_qwen35_q_proj_has_the_rows_of_the_bases_query_and_gate() {
    let adapter = |rows: usize| q_adapter(1, 2.0, (rows, 32), vec![1.0; 32], vec![0.5; rows]);
    let base = q_only_header("qwen35", (4, 32));
    adapter(4).check_base(&base).unwrap();
    assert!(matches!(adapter(2).check_base(&base), Err(LoraError::ShapeMismatch { .. })), "the query alone");
}

#[test]
fn with_inputs_replaces_every_a_and_keeps_b() {
    let adapter = q_adapter(2, 2.0, (2, 32), vec![1.0; 64], vec![0.5; 4]);
    let doubled = adapter.with_inputs(|name, mut a| {
        assert_eq!((name, a.shape.clone()), ("blk.0.attn_q.weight", vec![2, 32]));
        a.as_f32_mut()?.iter_mut().for_each(|v| *v *= 2.0);
        Ok(a)
    });
    assert_eq!(doubled.unwrap(), q_adapter(2, 2.0, (2, 32), vec![2.0; 64], vec![0.5; 4]));
}

#[test]
fn regression_delta_for_names_only_nonzero_targets_its_shape_checked_once_by_check_base() {
    let trained = q_adapter(1, 2.0, (2, 32), vec![1.0; 32], vec![0.5, 0.5]);
    assert!(trained.delta_for("blk.0.attn_q.weight").is_some());
    assert!(trained.delta_for("blk.0.attn_k.weight").is_none(), "not a target");
    let zero = q_adapter(1, 2.0, (2, 32), vec![1.0; 32], vec![0.0; 2]);
    assert!(zero.delta_for("blk.0.attn_q.weight").is_none(), "B @ A is zero");
}

#[test]
fn a_zero_adapter_leaves_every_weight_bit_identical() {
    // PEFT initialises B to zeros: an untrained adapter must not change the model at all,
    // on a packed 1-bit base (the target stays packed) and on an f32 one.
    for bytes in [bonsai_toy(false), bonsai_toy_f32(false)] {
        let file = toy_file(bytes);
        let zero = q_adapter(2, 16.0, (128, 128), pattern(256, 3), vec![0.0; 256]);
        let base = logits(&file, None);
        let adapted = logits(&file, Some(&zero));
        assert_eq!(
            base.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            adapted.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    // And at the seam: -0.0 stays -0.0 and the dtype stays packed.
    let q8 = synthetic_blocks(TYPE_Q8_0, 2, 7).unwrap();
    let zero = q_adapter(1, 2.0, (2, 32), vec![1.0; 32], vec![0.0; 2]);
    let t = adapted_weight(&CpuBackend, "blk.0.attn_q.weight", TYPE_Q8_0, &[32, 2], &q8, Some(&zero)).unwrap();
    assert_eq!(t.dtype, DType::Q8_0);
}

#[test]
fn regression_tiled_merge_matches_every_bit_of_the_serial_merge_including_the_tail() {
    // Neither width nor height divides the tile budget. Exercise zeros, cancellation,
    // and a rank that is not a SIMD width on both K-block types used by Q4_K_M.
    let (rows, cols, rank) = (101, 768, 7);
    let mut a = pattern(rank * cols, 5);
    a[..cols].fill(1.0e12);
    a[cols..2 * cols].fill(-1.0e12);
    let mut b = pattern(rows * rank, 9);
    for row in b.chunks_exact_mut(rank) {
        row[1] = row[0];
        row[3] = -0.0;
    }
    let adapter = q_adapter(rank, 13.0, (rows, cols), a, b);
    let name = "blk.0.attn_q.weight";
    let pair = adapter.delta_for(name).unwrap();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    for id in [bfi_gguf::TYPE_Q4_K, bfi_gguf::TYPE_Q6_K, TYPE_Q8_0] {
        let ty = bfi_gguf::lookup_type(id).unwrap();
        let bytes = synthetic_blocks(id, rows * cols / ty.block_elems, 7).unwrap();
        let mut reference = vec![0.0; rows * cols];
        bfi_gguf::dequant_tensor(ty, &bytes, &mut reference).unwrap();
        pair.merge_into(&mut reference, adapter.scale());
        let check = || {
            let actual = pair.merge_packed(ty, &bytes, adapter.scale()).unwrap();
            assert!(actual.iter().zip(&reference).all(|(x, y)| x.to_bits() == y.to_bits()));
        };
        bfi_core::with_sequential(check);
        pool.install(check);
        assert!(pair.merge_packed(ty, &bytes[1..], adapter.scale()).is_none());
    }
}

#[test]
fn a_target_is_dequantized_merged_and_kept_f32() {
    let (n_out, n_in, r) = (2usize, 32usize, 1usize);
    let (a, b) = (pattern(n_in, 5), vec![0.25, -0.5]);
    let adapter = q_adapter(r, 2.0, (n_out, n_in), a.clone(), b.clone());
    // Quantized base: dequantized, then merged.
    let q8 = synthetic_blocks(TYPE_Q8_0, 2, 7).unwrap();
    let mut base = vec![0.0f32; n_out * n_in];
    bfi_gguf::dequant_tensor(bfi_gguf::lookup_type(TYPE_Q8_0).unwrap(), &q8, &mut base).unwrap();
    let t = adapted_weight(&CpuBackend, "blk.0.attn_q.weight", TYPE_Q8_0, &[32, 2], &q8, Some(&adapter)).unwrap();
    assert_eq!((t.dtype, t.shape.clone()), (DType::F32, vec![n_out, n_in]));
    assert_eq!(t.as_f32().unwrap(), &naive_merge(&base, (n_out, n_in, r), &a, &b, 2.0)[..]);
    // F32 base, with a -0.0 the delta leaves alone.
    let mut w = pattern(n_out * n_in, 9);
    w[0] = -0.0;
    let zero_col = q_adapter(r, 2.0, (n_out, n_in), { let mut a = a.clone(); a[0] = 0.0; a }, b.clone());
    let t = adapted_weight(&CpuBackend, "blk.0.attn_q.weight", TYPE_F32, &[32, 2], &bfi_gguf::le_bytes_of(&w), Some(&zero_col)).unwrap();
    assert_eq!(t.as_f32().unwrap()[0].to_bits(), (-0.0f32).to_bits());
    // A tensor the adapter does not target is untouched.
    let other = adapted_weight(&CpuBackend, "blk.0.attn_k.weight", TYPE_Q8_0, &[32, 2], &q8, Some(&adapter)).unwrap();
    assert_eq!(other.dtype, DType::Q8_0);
}

#[test]
fn a_trained_adapter_changes_the_model_through_every_loader() {
    let file = toy_file(bonsai_toy(false));
    let adapter = q_adapter(2, 16.0, (128, 128), pattern(256, 3), pattern(256, 4));
    assert_ne!(logits(&file, None), logits(&file, Some(&adapter)));
    assert!(adapter.extra_bytes(file.header()) > 0, "a merged Q1_0 target costs f32 memory");
    assert_eq!(logits(&file, None), {
        let plain = load_model(&file, cpu()).unwrap();
        let mut state = SeqState::allocate(&plain.state_layout());
        plain.forward(&[1, 2, 3], &[0, 1, 2], &mut state).unwrap().values
    });
    // The streaming loader merges the same way as the file loader.
    let header = file.header();
    let mut stream = crate::StreamLoader::new_adapted(cpu(), header, Some(Arc::new(adapter.clone()))).unwrap();
    for info in &header.tensors {
        let bytes = file.tensor_bytes(&info.name).unwrap().to_vec();
        stream.accept(bfi_gguf::StreamedTensor { info: info.clone(), bytes }).unwrap();
    }
    let mut session = stream.finish(32, DType::F32).unwrap();
    assert_eq!(session.forward(&[1, 2, 3]).unwrap(), logits(&file, Some(&adapter)));
}

#[test]
fn the_stream_loader_refuses_a_target_that_never_arrived() {
    let file = toy_file(bonsai_toy(false));
    let header = file.header();
    let adapter = q_adapter(2, 16.0, (128, 128), pattern(256, 3), pattern(256, 4));
    let mut stream = crate::StreamLoader::new_adapted(cpu(), header, Some(Arc::new(adapter))).unwrap();
    for info in header.tensors.iter().filter(|t| t.name != "blk.0.attn_q.weight") {
        let bytes = file.tensor_bytes(&info.name).unwrap().to_vec();
        stream.accept(bfi_gguf::StreamedTensor { info: info.clone(), bytes }).unwrap();
    }
    let err = stream.finish(32, DType::F32).err().unwrap();
    assert!(matches!(err.downcast_ref::<LoraError>(), Some(LoraError::MissingTensor { tensor, .. }) if tensor == "blk.0.attn_q.weight"));
}

#[test]
fn the_base_is_checked_before_a_weight_is_read() {
    let file = toy_file(bonsai_toy(false));
    let header = file.header();
    let ok = q_adapter(2, 16.0, (128, 128), pattern(256, 3), pattern(256, 4));
    ok.check_base(header).unwrap();
    assert!(matches!(
        ok.clone().with_architecture("qwen35").check_base(header),
        Err(LoraError::ArchitectureMismatch { adapter, base }) if adapter == "qwen35" && base == "qwen3"
    ));
    let wrong_shape = q_adapter(2, 16.0, (128, 64), pattern(128, 3), pattern(256, 4));
    assert!(matches!(
        wrong_shape.check_base(header),
        Err(LoraError::ShapeMismatch { base_in: 128, adapter_in: 64, .. })
    ));
    let deep = write_f32_tensors(&[
        ("model.layers.9.self_attn.q_proj.lora_A.weight", vec![2, 128], pattern(256, 1)),
        ("model.layers.9.self_attn.q_proj.lora_B.weight", vec![128, 2], pattern(256, 2)),
    ]);
    let deep = LoraAdapter::from_parts(config(2, 2.0), &deep).unwrap();
    assert!(matches!(deep.check_base(header), Err(LoraError::MissingTensor { tensor, .. }) if tensor == "blk.9.attn_q.weight"));
    let err = load_model_with(&file, cpu(), Some(&deep)).err().unwrap();
    assert!(err.downcast_ref::<LoraError>().is_some(), "the refusal stays typed: {err:#}");

    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".to_string(), MetaValue::String("gpt2".into()));
    let gpt2 = ModelHeader::from_bytes(&write_gguf(&meta, &[]).unwrap()).unwrap();
    assert!(matches!(ok.check_base(&gpt2), Err(LoraError::UnsupportedArchitecture { base, .. }) if base == "gpt2"));
}
