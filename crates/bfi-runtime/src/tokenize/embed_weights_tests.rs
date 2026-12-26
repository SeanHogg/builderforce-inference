//! Which matrices a model's file must hold to be embedded with
//! ([`EmbedRefusal::OtherMatrixType`]).

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, MetaValue, TYPE_F16, TYPE_F32, TYPE_Q8_0};

use super::*;

fn tensor(name: &str, dims: &[u64], id: u32) -> TensorWrite {
    let ty = lookup_type(id).unwrap();
    let bytes = ty.bytes_for_elems(dims.iter().product()).unwrap();
    TensorWrite { name: name.into(), dims: dims.to_vec(), ty, data: vec![0; bytes as usize] }
}

pub(super) fn matrix(name: &str, id: u32) -> TensorWrite {
    tensor(name, &[32, 2], id)
}

fn norm() -> TensorWrite {
    tensor("output_norm.weight", &[32], TYPE_F32)
}

/// The refusal of a Qwen3-Embedding 0.6B file with the right end token, `extra` keys and `tensors`.
fn refusal_with(extra: &[(&str, MetaValue)], tensors: &[TensorWrite]) -> Option<EmbedRefusal> {
    let text = |v: &str| MetaValue::String(v.into());
    let mut meta = BTreeMap::from([
        ("general.architecture".to_string(), text("qwen3")),
        ("general.basename".to_string(), text("qwen3-embedding")),
        ("general.size_label".to_string(), text("0.6B")),
        ("tokenizer.ggml.eos_token_id".to_string(), MetaValue::U32(151_643)),
    ]);
    meta.extend(extra.iter().map(|(k, v)| (k.to_string(), v.clone())));
    EmbedRefusal::of(&ModelHeader::from_bytes(&write_gguf(&meta, tensors).unwrap()).unwrap())
}

fn other(found: Option<(&str, u32)>) -> Option<EmbedRefusal> {
    let found = found.map(|(name, id)| (name.to_string(), id));
    Some(EmbedRefusal::OtherMatrixType { model: "qwen3-embedding-0.6b", needs: TYPE_Q8_0, found })
}

#[test]
fn a_file_of_q8_0_matrices_is_embedded_with_whatever_its_norms_are() {
    assert_eq!(refusal_with(&[], &[matrix("a", TYPE_Q8_0), norm(), matrix("b", TYPE_Q8_0)]), None);
}

#[test]
fn regression_one_matrix_of_another_type_is_refused() {
    // regression: its vectors were stored under the revision of the Q8_0 file's.
    let mixed = [matrix("a", TYPE_Q8_0), norm(), matrix("b", TYPE_F16)];
    assert_eq!(refusal_with(&[], &mixed), other(Some(("b", TYPE_F16))));
}

#[test]
fn regression_a_file_of_another_type_is_refused_and_says_which() {
    // regression: an F16 or F32 conversion was embedded with as the Q8_0 file is.
    for id in [TYPE_F16, TYPE_F32] {
        let refused = refusal_with(&[], &[matrix("a", id), norm()]);
        assert_eq!(refused, other(Some(("a", id))));
        let says = refused.unwrap().to_string();
        let name = lookup_type(id).unwrap().name;
        assert!(says.starts_with("embedding_refused: ") && says.contains(name) && says.contains("Q8_0"), "{says}");
    }
}

#[test]
fn regression_a_file_without_a_matrix_is_refused() {
    // regression: nothing showed that the file held Q8_0 weights, and it passed.
    assert_eq!(refusal_with(&[], &[]), other(None));
    assert_eq!(refusal_with(&[], &[norm()]), other(None));
}

#[test]
fn the_tensors_decide_and_not_what_the_metadata_says() {
    let says = |file_type: u32, name: &str| {
        [("general.file_type", MetaValue::U32(file_type)), ("general.name", MetaValue::String(name.into()))]
    };
    // 7 is "mostly Q8_0", 1 "mostly F16".
    let claims_q8 = says(7, "Qwen3-Embedding-0.6B-Q8_0");
    assert_eq!(refusal_with(&claims_q8, &[matrix("a", TYPE_F16)]), other(Some(("a", TYPE_F16))));
    assert_eq!(refusal_with(&says(1, "Qwen3-Embedding-0.6B-f16"), &[matrix("a", TYPE_Q8_0)]), None);
}

#[test]
fn a_wrong_end_token_is_named_before_wrong_weights() {
    let chat_end = [("tokenizer.ggml.eos_token_id", MetaValue::U32(151_645))];
    let refused = refusal_with(&chat_end, &[matrix("a", TYPE_F16)]);
    assert!(matches!(refused, Some(EmbedRefusal::OtherEndToken { names: Some(151_645), .. })), "{refused:?}");
}
