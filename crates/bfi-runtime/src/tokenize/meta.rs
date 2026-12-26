//! GGUF metadata readers shared by the BPE and SentencePiece tokenizers.

use bfi_gguf::{MetaValue, ModelHeader};

/// GGUF `tokenizer.ggml.token_type` default (`LLAMA_TOKEN_TYPE_NORMAL`).
pub(super) const NORMAL_TOKEN_TYPE: i64 = 1;
/// `LLAMA_TOKEN_TYPE_CONTROL`: a marker, decoded to nothing in a SentencePiece vocabulary.
pub(super) const CONTROL_TOKEN_TYPE: i64 = 3;
/// `LLAMA_TOKEN_TYPE_USER_DEFINED`: matched whole in text, decoded to its text.
pub(super) const USER_DEFINED_TOKEN_TYPE: i64 = 4;

pub(super) fn meta_u32(h: &ModelHeader, key: &str) -> Option<u32> {
    h.get(key).and_then(|v| v.as_u64()).map(|x| x as u32)
}

/// The end token the file names. SentencePiece has one when it does not (llama.cpp's default, 2).
pub(super) fn eos_id(h: &ModelHeader) -> Option<u32> {
    let sentence_piece = h.get_str("tokenizer.ggml.model") == Some("llama");
    meta_u32(h, "tokenizer.ggml.eos_token_id").or(sentence_piece.then_some(2))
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
