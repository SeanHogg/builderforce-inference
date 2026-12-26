//! One model whose tensors are written with as few dims as they have, or padded with 1s to
//! four as ggml's writer does now: every load answers the same.

use super::family_tests::{family_toys, toy_meta};
use super::hybrid_fixtures::Hybrid;
use super::*;
use crate::lora::write_f32_tensors;
use crate::test_fixtures::{pattern, stream_session};
use crate::{load_model_with, LoraAdapter, LoraConfig};
use bfi_gguf::writer::TensorWrite;

/// `gguf` with every tensor's dims, 1s at their end left out, replaced by `dims` of them.
fn rewritten(gguf: &[u8], dims: impl Fn(&[u64]) -> Vec<u64>) -> Vec<u8> {
    let file = bfi_gguf::GgufFile::from_bytes("toy.gguf", gguf.to_vec()).unwrap();
    let tensors: Vec<_> = file
        .header()
        .tensors
        .iter()
        .map(|t| TensorWrite {
            name: t.name.clone(),
            dims: dims(&t.dims),
            ty: bfi_gguf::require_type(t.ggml_type, &t.name).unwrap(),
            data: file.tensor_bytes(&t.name).unwrap().to_vec(),
        })
        .collect();
    write_gguf(&file.header().metadata, &tensors).unwrap()
}

fn padded(dims: &[u64]) -> Vec<u64> {
    let mut four = dims.to_vec();
    four.resize(4, 1);
    four
}

/// The logits of a prompt and of one more token, from a file load and, for a family that
/// `BfiEngine` streams, from its load too.
fn answers(gguf: &[u8], adapter: Option<&LoraAdapter>) -> Vec<Vec<f32>> {
    let (_dir, file) = open_bytes(gguf);
    let model = load_model_with(&file, Arc::new(CpuBackend), adapter).unwrap();
    let ids = [1, 2, 0, 3].map(|id| id % model.n_vocab() as u32);
    let mut state = SeqState::allocate(&model.state_layout());
    let mut out = vec![
        model.forward(&ids[..3], &[0, 1, 2], &mut state).unwrap().values,
        model.forward(&ids[3..], &[3], &mut state).unwrap().values,
    ];
    if streamed_architectures(StreamBackend::Cpu).contains(&model.architecture()) {
        let mut session = stream_session(gguf, adapter, 8).unwrap();
        out.push(session.forward(&ids[..3]).unwrap());
        out.push(session.forward(&ids[3..]).unwrap());
    }
    out
}

/// `gguf` answers alike as it is, with the fewest dims and with four.
fn answers_alike(what: &str, gguf: &[u8], adapter: Option<&LoraAdapter>) {
    let want = answers(gguf, adapter);
    assert!(want.iter().flatten().all(|v| v.is_finite()), "{what}");
    assert_eq!(answers(&rewritten(gguf, <[u64]>::to_vec), adapter), want, "{what}: the fewest dims");
    assert_eq!(answers(&rewritten(gguf, padded), adapter), want, "{what}: four dims");
}

#[test]
fn regression_a_file_with_padded_dims_answers_as_the_plain_one_in_every_family() {
    // regression: the padding was taken for the shape, so no file that a current llama-quantize
    // wrote loaded ("token_embd n_embd 1 != embedding_length").
    answers_alike("qwen3", &synthetic_qwen3(), None);
    answers_alike("qwen3, quantized", &synthetic_qwen3_quant_mix(), None);
    for (arch, tensors) in family_toys() {
        answers_alike(arch, &write_gguf(&toy_meta(arch, 2), &tensors).unwrap(), None);
    }
    // One V head: `ssm_beta` and `ssm_alpha` are [8, 1], and `ssm_a` and `ssm_dt` are [1].
    answers_alike("qwen35, one V head", &synthetic_qwen35(), None);
    let hybrid = Hybrid::quantized(TYPE_Q8_0);
    answers_alike("qwen35, quantized", &write_gguf(&hybrid.meta, &hybrid.tensors).unwrap(), None);
}

#[test]
fn a_matrix_of_one_row_is_the_same_in_either_form_with_and_without_an_adapter() {
    // One token and one FFN value: the embedding, the output, gate and up are all [8, 1].
    let mut tensors = vec![
        f32_write("token_embd.weight", vec![8, 1], 0.02),
        ones_write("output_norm.weight", vec![8]),
        f32_write("output.weight", vec![8, 1], 0.01),
    ];
    tensors.extend(qwen3_dense_layer_f32(0, 1));
    let gguf = write_gguf(&qwen3_toy_meta(1, 1), &tensors).unwrap();
    answers_alike("one row", &gguf, None);

    let adapter = write_f32_tensors(&[
        ("model.layers.0.mlp.up_proj.lora_A.weight", vec![2, 8], pattern(16, 3)),
        ("model.layers.0.mlp.up_proj.lora_B.weight", vec![1, 2], vec![1.0, -2.0]),
    ]);
    let config = LoraConfig { r: 2, alpha: 16.0, rslora: false, target_modules: None, base_model: None };
    let adapter = LoraAdapter::from_parts(config, &adapter).unwrap();
    answers_alike("one row, adapted", &gguf, Some(&adapter));
    assert_ne!(answers(&gguf, Some(&adapter)), answers(&gguf, None), "the adapter's row is applied");
}
