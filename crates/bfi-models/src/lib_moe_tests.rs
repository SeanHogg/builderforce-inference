//! The MoE families through the registry, on the toys of [`super::moe_fixtures`].

use super::moe_fixtures::{MoeToy, N_EMBD, N_EXPERT, N_FF_EXP, N_USED};
use super::moe_reference;
use super::*;
use crate::lora::{write_f32_tensors, LoraAdapter, LoraConfig, LoraError};
use crate::weights::WeightSource;
use bfi_core::max_rel_err;

#[path = "lib_moe_streamed_tests.rs"]
mod streamed;

pub(super) const TOKENS: [u32; 7] = [1, 7, 0, 11, 3, 3, 9];

fn toys() -> [MoeToy; 2] {
    [MoeToy::qwen3moe(), MoeToy::glm4moe()]
}

/// The logits after each of [`TOKENS`], forwarded `chunk` at a time.
pub(super) fn logits(model: &dyn Model, chunk: usize) -> Vec<Vec<f32>> {
    logits_onto(model, &mut SeqState::allocate(&model.state_layout()), chunk)
}

/// [`logits`] of the tokens that `state` does not hold yet.
pub(super) fn logits_onto(model: &dyn Model, state: &mut SeqState, chunk: usize) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    for tokens in TOKENS[state.n..].chunks(chunk) {
        let pos: Vec<i32> = (0..tokens.len()).map(|i| (state.n + i) as i32).collect();
        rows.extend(model.forward_each(tokens, &pos, state).unwrap().into_iter().map(|l| l.values));
    }
    rows
}

pub(super) fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
    rows.iter().map(|row| row.iter().map(|v| v.to_bits()).collect()).collect()
}

/// Every row of `got` is within 1e-3 of the largest logit of `want`'s: the kernels' `exp` is
/// an approximation, and sums run in another order.
pub(super) fn assert_near(what: &str, got: &[Vec<f32>], want: &[Vec<f32>]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (t, (got, want)) in got.iter().zip(want).enumerate() {
        let err = max_rel_err(got, want);
        assert!(err < 1e-3, "{what}, token {t}: {err}\n{got:?}\n{want:?}");
    }
}

#[test]
fn both_families_give_the_logits_of_the_formula() {
    for toy in toys() {
        let model = toy.load().unwrap();
        assert_eq!(model.architecture(), toy.family.name);
        assert_near(toy.family.name, &logits(model.as_ref(), TOKENS.len()), &moe_reference::logits(&toy, &TOKENS));
    }
}

#[test]
fn a_glm4moe_file_without_the_optional_tensors_gives_the_logits_of_the_formula() {
    let mut toy = MoeToy::glm4moe();
    for suffix in ["attn_q_norm.weight", "attn_k_norm.weight", "attn_q.bias", "attn_k.bias", "attn_v.bias"] {
        toy.drop_tensors(suffix);
    }
    let got = logits(toy.load().unwrap().as_ref(), TOKENS.len());
    assert_near("glm4moe", &got, &moe_reference::logits(&toy, &TOKENS));
}

#[test]
fn a_tokens_bits_do_not_depend_on_its_batch() {
    for toy in toys().into_iter().chain(toys().map(MoeToy::with_packed_experts)) {
        let model = toy.load().unwrap();
        let whole = logits(model.as_ref(), TOKENS.len());
        assert!(whole.iter().flatten().all(|v| v.is_finite()), "{}", toy.family.name);
        for chunk in [1, 2, 3] {
            assert_eq!(bits(&logits(model.as_ref(), chunk)), bits(&whole), "{} by {chunk}", toy.family.name);
        }
    }
}

#[test]
fn a_store_with_room_for_one_expert_gives_the_same_bits() {
    for toy in toys() {
        let want = bits(&logits(toy.load().unwrap().as_ref(), TOKENS.len()));
        let mut asked = Vec::new();
        for capacity in [1, 2, N_EXPERT] {
            // The store itself fails when more are asked for, or some are still held.
            let (model, store) = toy.load_limited(capacity);
            assert_eq!(bits(&logits(&model, TOKENS.len())), want, "{} capacity {capacity}", toy.family.name);
            asked.push(store.take_asked());
        }
        assert!(asked[0].len() > 2 * N_USED, "tokens of a batch choose different experts of the two layers: {:?}", asked[0]);
        assert!(asked.iter().all(|a| *a == asked[0]), "{asked:?}");
    }
}

#[test]
fn a_store_without_room_is_an_error_that_names_the_layer() {
    let (model, _store) = MoeToy::glm4moe().load_limited(0);
    let mut state = SeqState::allocate(&model.state_layout());
    let err = model.forward(&[1], &[0], &mut state).unwrap_err().to_string();
    assert_eq!(err, "blk.1: there is no room for one expert");
}

#[test]
fn equal_experts_are_the_dense_ffn_they_all_are() {
    // The normalised weights sum to 1, up to rounding: the tolerance of `assert_near`.
    let mut moe = MoeToy::qwen3moe();
    let mut dense = MoeToy::qwen3moe();
    dense.drop_tensors(".ffn_gate_inp.weight");
    fn experts(toy: &mut MoeToy) -> impl Iterator<Item = &mut bfi_gguf::writer::TensorWrite> {
        toy.tensors.iter_mut().filter(|t| t.name.ends_with("_exps.weight"))
    }
    for (stacked, one) in experts(&mut moe).zip(experts(&mut dense)) {
        assert_eq!(stacked.name, one.name);
        one.data.truncate(4 * N_EMBD * N_FF_EXP);
        one.dims.truncate(2);
        one.name = one.name.replace("_exps", "");
        stacked.data = one.data.repeat(N_EXPERT);
    }
    let mut meta = super::family_tests::toy_meta("qwen3", 2);
    for (key, value) in &dense.meta {
        if let Some(rest) = key.strip_prefix("qwen3moe.").filter(|rest| !rest.starts_with("expert_")) {
            meta.insert(format!("qwen3.{rest}"), value.clone());
        }
    }
    meta.insert("qwen3.feed_forward_length".into(), MetaValue::U32(N_FF_EXP as u32));
    dense.meta = meta;
    let [got, want] = [&moe, &dense].map(|toy| logits(toy.load().unwrap().as_ref(), TOKENS.len()));
    assert_near("equal experts", &got, &want);
}

#[test]
fn an_expert_is_its_slice_of_the_files_tensors() {
    let toy = MoeToy::qwen3moe().with_packed_experts();
    let (_dir, file) = toy.open();
    let name = "blk.1.ffn_down_exps.weight";
    let load = |dims| WeightSource::new(&file, None).load_stacked(&CpuBackend, name, dims);
    let parts = load([N_FF_EXP, N_EMBD, N_EXPERT]).unwrap();
    let whole = file.tensor_bytes(name).unwrap().to_vec();
    assert_eq!(parts.len(), N_EXPERT);
    for (part, bytes) in parts.iter().zip(whole.chunks(whole.len() / N_EXPERT)) {
        assert_eq!((part.shape.as_slice(), part.dtype), (&[N_EMBD, N_FF_EXP][..], DType::Q8_0));
        assert_eq!(part.packed_bytes().unwrap(), bytes);
    }
    let err = load([N_EMBD, N_FF_EXP, N_EXPERT]).unwrap_err().to_string();
    assert_eq!(err, "blk.1.ffn_down_exps.weight shape [5, 32, 64] != expected [5, 64, 32]");
}

#[test]
fn a_layer_of_one_expert_loads_though_its_file_has_no_third_dim() {
    // The last dim, 1, left out: experts of two dims and a router of one. Then written.
    let [without, with] = [false, true].map(|written| {
        let mut toy = MoeToy::qwen3moe();
        for t in toy.tensors.iter_mut().filter(|t| t.name.ends_with("_exps.weight") || t.name.ends_with("ffn_gate_inp.weight")) {
            t.dims.pop();
            t.data.truncate(4 * t.dims.iter().product::<u64>() as usize);
            if written {
                t.dims.push(1);
            }
        }
        toy.set("expert_count", MetaValue::U32(1));
        toy.set("expert_used_count", MetaValue::U32(1));
        let (_dir, file) = toy.open();
        let n_dims = |name: &str| file.header().tensor(name).unwrap().dims.len();
        let dims = [n_dims("blk.0.ffn_up_exps.weight"), n_dims("blk.0.ffn_gate_inp.weight")];
        (dims, logits(toy.load().unwrap().as_ref(), 3))
    });
    assert_eq!(without.0, [2, 1], "the file has no dim of 1");
    assert!(without.1.iter().flatten().all(|v| v.is_finite()));
    assert_eq!(bits(&without.1), bits(&with.1));
}

#[test]
fn no_expert_is_placed_before_the_whole_file_is_checked() {
    // The experts alone are packed, so theirs are the only packed uploads.
    let load = |toy: &MoeToy| {
        let backend = Arc::new(crate::test_recording::Recording::new());
        let (_dir, file) = toy.open();
        let refused = load_model(&file, backend.clone()).err().map(|e| format!("{e:#}"));
        (refused, backend.take_uploads().len())
    };
    assert_eq!(load(&MoeToy::glm4moe().with_packed_experts()), (None, 2 * 3 * N_EXPERT), "two layers of experts");
    for name in ["output_norm.weight", "blk.2.ffn_down_shexp.weight", "blk.2.exp_probs_b.bias", "blk.2.ffn_down_exps.weight"] {
        let mut toy = MoeToy::glm4moe().with_packed_experts();
        toy.drop_tensors(name);
        let (refused, placed) = load(&toy);
        assert!(refused.unwrap().contains(&format!("missing tensor {name}")));
        assert_eq!(placed, 0, "{name} is missing");
        if name != "output_norm.weight" {
            toy.add(name, &[N_EMBD + 1, 3]);
            let (refused, placed) = load(&toy);
            assert!(refused.unwrap().contains(name.trim_end_matches(".weight")), "{name}");
            assert_eq!(placed, 0, "{name} is misshapen");
        }
    }
}

#[test]
fn only_the_blocks_that_run_are_counted_and_loaded() {
    let toy = MoeToy::glm4moe();
    let (_dir, file) = toy.open();
    assert_eq!(check_header(file.header()).unwrap(), KvShape { n_layer: 3, n_head_kv: 1, head_dim: 16, values: KvValues::Separate, trained_ctx: 16 });
    assert_eq!(sequence_shape(file.header()).unwrap().kv.n_layer, 3);
    let model = load_model(&file, Arc::new(CpuBackend)).unwrap();
    assert_eq!((model.n_layer(), model.state_layout().n_layer), (3, 3));
}

#[test]
fn a_missing_or_misshapen_tensor_is_refused_by_name() {
    for name in ["blk.1.ffn_gate_inp.weight", "blk.1.ffn_up_exps.weight", "blk.2.exp_probs_b.bias", "blk.2.ffn_down_shexp.weight", "blk.0.ffn_gate.weight", "blk.0.post_attention_norm.weight"] {
        let mut toy = MoeToy::glm4moe();
        toy.drop_tensors(name);
        assert!(toy.refusal().contains(&format!("missing tensor {name}")), "{name}");
        toy.add(name, &[N_EMBD + 1, 3]);
        if !name.ends_with("norm.weight") {
            let name = name.trim_end_matches(".weight");
            assert!(toy.refusal().contains(name), "{}", toy.refusal());
        }
    }
}

#[test]
fn one_of_the_two_qk_norms_is_refused_by_the_missing_ones_name() {
    for name in ["blk.1.attn_q_norm.weight", "blk.1.attn_k_norm.weight"] {
        let mut toy = MoeToy::glm4moe();
        toy.drop_tensors(name);
        assert!(toy.refusal().contains(&format!("missing tensor {name}")));
    }
    let mut toy = MoeToy::qwen3moe();
    toy.drop_tensors("attn_q_norm.weight");
    toy.drop_tensors("attn_k_norm.weight");
    assert!(toy.refusal().contains("missing tensor blk.0.attn_q_norm.weight"), "qwen3moe always has them");
}

#[test]
fn a_bias_the_family_does_not_add_is_refused_by_name() {
    for name in ["blk.0.attn_q.bias", "blk.1.exp_probs_b.bias", "blk.0.ffn_gate_inp.bias"] {
        let mut toy = MoeToy::qwen3moe();
        toy.add(name, &[N_EMBD]);
        assert!(toy.refusal().contains(name), "{}", toy.refusal());
    }
    let mut toy = MoeToy::glm4moe();
    toy.add("blk.2.attn_output.bias", &[N_EMBD]);
    assert!(toy.refusal().contains("blk.2.attn_output.bias"), "{}", toy.refusal());
}

#[test]
fn a_rope_no_family_runs_is_refused_by_key() {
    let mut toy = MoeToy::glm4moe();
    toy.set("rope.dimension_sections", MetaValue::Array([8, 12, 12, 0].map(MetaValue::U32).to_vec()));
    assert!(toy.refusal().contains("rope.dimension_sections"), "{}", toy.refusal());
    toy.set("rope.dimension_sections", MetaValue::Array([0; 4].map(MetaValue::U32).to_vec()));
    toy.load().unwrap();
    toy.set("rope.dimension_count", MetaValue::U32(18));
    assert!(toy.refusal().contains("rope.dimension_count 18 is wider than a head of 16"), "{}", toy.refusal());
}

#[test]
fn a_streamed_load_takes_qwen3moe_on_the_cpu_alone_and_refuses_glm4moe() {
    let toy = MoeToy::qwen3moe();
    let bytes = write_gguf(&toy.meta, &toy.tensors).unwrap();
    let mut session = crate::test_fixtures::stream_session(&bytes, None, 8).unwrap();
    assert_eq!(session.architecture(), "qwen3moe");
    assert!(session.forward(&TOKENS).unwrap().iter().all(|v| v.is_finite()));
    assert_not_on_a_gpu(&toy);
    assert_not_streamed(&MoeToy::glm4moe());
}

/// A browser loads the family neither for its CPU nor for its GPU, and says its name.
pub(super) fn assert_not_streamed(toy: &MoeToy) {
    let bytes = write_gguf(&toy.meta, &toy.tensors).unwrap();
    let cpu = crate::test_fixtures::stream_session(&bytes, None, 8).err().expect("a streamed load");
    assert_refused_by_name(toy, &cpu);
    assert_not_on_a_gpu(toy);
}

fn assert_not_on_a_gpu(toy: &MoeToy) {
    let header = bfi_gguf::ModelHeader::from_bytes(&write_gguf(&toy.meta, &toy.tensors).unwrap()).unwrap();
    let gpu = crate::qwen3::streamed_dense_config(&header, "WebGPU engine").err().expect("a load onto a GPU");
    assert_refused_by_name(toy, &gpu);
}

fn assert_refused_by_name(toy: &MoeToy, refused: &anyhow::Error) {
    let refused = refused.to_string();
    assert!(refused.starts_with(&format!("architecture '{}' is not supported", toy.family.name)), "{refused}");
}

#[test]
fn an_adapter_is_refused_by_its_expert_target_or_the_models_family() {
    let err = adapter("mlp.experts.3.gate_proj").err().expect("an expert target");
    assert!(matches!(&err, LoraError::UnsupportedTarget { module, .. } if module == "mlp.experts.3.gate_proj"), "{err}");
    toys().iter().for_each(assert_no_adapter);
}

/// An adapter of layer 1's `module`.
fn adapter(module: &str) -> Result<LoraAdapter, LoraError> {
    let [a, b] = ["A", "B"].map(|half| format!("model.layers.1.{module}.lora_{half}.weight"));
    let bytes = write_f32_tensors(&[(a.as_str(), vec![1, N_EMBD], vec![1.0; N_EMBD]), (b.as_str(), vec![N_EMBD, 1], vec![1.0; N_EMBD])]);
    let config = LoraConfig { r: 1, alpha: 1.0, rslora: false, target_modules: None, base_model: None };
    LoraAdapter::from_parts(config, &bytes)
}

/// The family takes no adapter, and says its name.
pub(super) fn assert_no_adapter(toy: &MoeToy) {
    let adapter = adapter("self_attn.q_proj").unwrap();
    let (_dir, file) = toy.open();
    let err = load_model_with(&file, Arc::new(CpuBackend), Some(&adapter)).err().expect("an adapter on a MoE base");
    assert!(matches!(LoraError::in_chain(&err), Some(LoraError::UnsupportedArchitecture { base, .. }) if base == toy.family.name), "{err:#}");
}
