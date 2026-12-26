//! GGUF metadata readers shared by the BPE and SentencePiece tokenizers.

use bfi_gguf::{MetaValue, ModelHeader};

/// GGUF `tokenizer.ggml.token_type` default (`LLAMA_TOKEN_TYPE_NORMAL`).
pub(super) const NORMAL_TOKEN_TYPE: i64 = 1;
/// `LLAMA_TOKEN_TYPE_CONTROL`: a marker, decoded to nothing in a SentencePiece vocabulary.
pub(super) const CONTROL_TOKEN_TYPE: i64 = 3;
/// `LLAMA_TOKEN_TYPE_USER_DEFINED`: matched whole in text, decoded to its text.
pub(super) const USER_DEFINED_TOKEN_TYPE: i64 = 4;

/// The number at `key`; `None` also for one that no token id can be, which is never cut to fit.
pub(super) fn meta_u32(h: &ModelHeader, key: &str) -> Option<u32> {
    h.get(key).and_then(|v| v.as_u64()).and_then(|x| u32::try_from(x).ok())
}

pub(super) const EOS_KEY: &str = "tokenizer.ggml.eos_token_id";

/// The end token the file names. SentencePiece has one when it does not (llama.cpp's default, 2).
pub(super) fn eos_id(h: &ModelHeader) -> Option<u32> {
    let sentence_piece = h.get_str("tokenizer.ggml.model") == Some("llama");
    meta_u32(h, EOS_KEY).or(sentence_piece.then_some(2))
}

/// `v` where it is an integer of zero or more. A boolean is not one.
pub(super) fn whole_number(v: &MetaValue) -> Option<u64> {
    match v {
        MetaValue::Bool(_) => None,
        other => other.as_u64(),
    }
}

/// `v` as a refusal names it: a number by its digits, anything else by its kind, so that a
/// message never holds a text or a list out of the file.
pub(super) fn describe_value(v: &MetaValue) -> String {
    match v {
        MetaValue::String(_) => "a string".into(),
        MetaValue::Array(_) => "a list".into(),
        MetaValue::Bool(_) => "a boolean".into(),
        MetaValue::F32(x) => format!("the fraction {x:?}"),
        MetaValue::F64(x) => format!("the fraction {x:?}"),
        MetaValue::I8(x) => x.to_string(),
        MetaValue::I16(x) => x.to_string(),
        MetaValue::I32(x) => x.to_string(),
        MetaValue::I64(x) => x.to_string(),
        MetaValue::U8(x) => x.to_string(),
        MetaValue::U16(x) => x.to_string(),
        MetaValue::U32(x) => x.to_string(),
        MetaValue::U64(x) => x.to_string(),
    }
}

pub(super) fn meta_bool(h: &ModelHeader, key: &str) -> Option<bool> {
    h.get(key).and_then(|v| v.as_u64()).map(|x| x != 0)
}

fn meta_int(v: &MetaValue) -> Option<i64> {
    match v {
        MetaValue::I32(x) => Some(*x as i64),
        MetaValue::I64(x) => Some(*x),
        MetaValue::I8(x) => Some(*x as i64),
        MetaValue::I16(x) => Some(*x as i64),
        other => other.as_u64().map(|x| x as i64),
    }
}

/// Per-token `tokenizer.ggml.token_type`, normal for a missing key or entry.
pub(super) fn token_types(h: &ModelHeader, n: usize) -> Vec<i64> {
    let mut types = vec![NORMAL_TOKEN_TYPE; n];
    if let Some(MetaValue::Array(raw)) = h.get("tokenizer.ggml.token_type") {
        for (t, v) in types.iter_mut().zip(raw) {
            if let Some(x) = meta_int(v) {
                *t = x;
            }
        }
    }
    types
}

/// `tokenizer.ggml.scores` as f32 (empty when absent).
pub(super) fn token_scores(h: &ModelHeader) -> Vec<f32> {
    match h.get("tokenizer.ggml.scores") {
        Some(MetaValue::Array(v)) => v.iter().map(|s| s.as_f64().unwrap_or(0.0) as f32).collect(),
        _ => Vec::new(),
    }
}

/// A `<0xXX>` byte-fallback token's byte.
pub(super) fn parse_byte_token(s: &str) -> Option<u8> {
    let rest = s.strip_prefix("<0x")?.strip_suffix('>')?;
    if rest.len() != 2 {
        return None;
    }
    u8::from_str_radix(rest, 16).ok()
}

#[cfg(test)]
mod tests {
    use bfi_gguf::writer::write_gguf;

    use super::*;

    #[test]
    fn regression_a_number_too_large_for_a_token_id_is_not_cut_to_fit() {
        // regression: 2^32 + 7 was read as token 7.
        let meta = std::collections::BTreeMap::from([("k".to_string(), MetaValue::U64((1 << 32) + 7))]);
        let h = ModelHeader::from_bytes(&write_gguf(&meta, &[]).unwrap()).unwrap();
        assert_eq!(meta_u32(&h, "k"), None);
    }

    #[test]
    fn only_an_integer_of_zero_or_more_is_a_whole_number() {
        assert_eq!(whole_number(&MetaValue::U32(3)), Some(3));
        assert_eq!(whole_number(&MetaValue::I64(3)), Some(3));
        for other in [MetaValue::I32(-1), MetaValue::Bool(true), MetaValue::F32(3.0), MetaValue::String("3".into())] {
            assert_eq!(whole_number(&other), None, "{other:?}");
        }
    }

    #[test]
    fn a_value_is_described_by_its_digits_or_its_kind() {
        assert_eq!(describe_value(&MetaValue::I32(-1)), "-1");
        assert_eq!(describe_value(&MetaValue::U64(1 << 32)), "4294967296");
        assert_eq!(describe_value(&MetaValue::String("secret".into())), "a string");
        assert_eq!(describe_value(&MetaValue::Array(vec![MetaValue::U8(3)])), "a list");
    }
}
