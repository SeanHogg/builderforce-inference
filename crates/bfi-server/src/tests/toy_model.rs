//! A server over a real engine: a one-layer qwen3 small enough to write out here, whose
//! tokenizer each test chooses.

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, write_to, TensorWrite};
use bfi_gguf::{le_bytes_of, lookup_type, MetaValue, TYPE_F32};

use crate::{AppState, ServerConfig};

/// The context the toy is loaded with.
pub(super) const CTX: usize = 64;
const WIDTH: u64 = 8;
/// The one K/V head's width; the two query heads fill `WIDTH`.
const HEAD: u64 = 4;
const FF: u64 = 16;

/// The printable ASCII characters, and `space` and `newline` as the vocabulary writes them.
pub(super) fn letters(space: char, newline: char) -> Vec<String> {
    ('!'..='~').chain([space, newline]).map(String::from).collect()
}

/// [`letters`] of a byte-level vocabulary, which has its own characters for the blanks.
pub(super) fn byte_level_letters() -> Vec<String> {
    letters('Ġ', 'Ċ')
}

/// A list of texts as GGUF metadata.
pub(super) fn strings(items: Vec<String>) -> MetaValue {
    MetaValue::Array(items.into_iter().map(MetaValue::String).collect())
}

/// Serve the toy with the metadata `tokenizer` (keys under `tokenizer.ggml.`, or a whole key). The file
/// lives as long as the returned directory.
pub(super) fn serve(tokenizer: &[(&str, MetaValue)]) -> (AppState, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("toy.gguf");
    write_to(&path, &gguf(tokenizer)).unwrap();
    (AppState::new(ServerConfig { model_path: Some(path), ..ServerConfig::default() }), dir)
}

/// The toy's GGUF bytes with the metadata `tokenizer`, for a fixture that serves it (a pull
/// stores them, a load reads them).
pub(super) fn bytes(tokenizer: &[(&str, MetaValue)]) -> Vec<u8> {
    gguf(tokenizer)
}

fn gguf(tokenizer: &[(&str, MetaValue)]) -> Vec<u8> {
    let sizes = [
        ("block_count", 1),
        ("embedding_length", WIDTH),
        ("feed_forward_length", FF),
        ("context_length", CTX as u64),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", HEAD),
    ];
    let mut meta: BTreeMap<_, _> = sizes.map(|(key, n)| (format!("qwen3.{key}"), MetaValue::U32(n as u32))).into();
    meta.insert("general.architecture".into(), MetaValue::String("qwen3".into()));
    meta.extend(tokenizer.iter().map(|(key, v)| (if key.contains('.') { key.to_string() } else { format!("tokenizer.ggml.{key}") }, v.clone())));
    let vocab = match meta.get("tokenizer.ggml.tokens") {
        Some(MetaValue::Array(tokens)) => tokens.len() as u64,
        _ => 1,
    };

    let shapes: [(&str, &[u64]); 13] = [
        ("token_embd", &[WIDTH, vocab]),
        ("output_norm", &[WIDTH]),
        ("blk.0.attn_norm", &[WIDTH]),
        ("blk.0.attn_q", &[WIDTH, 2 * HEAD]),
        ("blk.0.attn_k", &[WIDTH, HEAD]),
        ("blk.0.attn_v", &[WIDTH, HEAD]),
        ("blk.0.attn_output", &[2 * HEAD, WIDTH]),
        ("blk.0.attn_q_norm", &[HEAD]),
        ("blk.0.attn_k_norm", &[HEAD]),
        ("blk.0.ffn_norm", &[WIDTH]),
        ("blk.0.ffn_gate", &[WIDTH, FF]),
        ("blk.0.ffn_up", &[WIDTH, FF]),
        ("blk.0.ffn_down", &[FF, WIDTH]),
    ];
    let tensors: Vec<TensorWrite> = shapes
        .iter()
        .map(|(name, dims)| {
            let values: Vec<f32> = (0..dims.iter().product::<u64>()).map(|i| ((i * 7919) % 2003) as f32 / 2003.0 - 0.3).collect();
            TensorWrite { name: format!("{name}.weight"), dims: dims.to_vec(), ty: lookup_type(TYPE_F32).unwrap(), data: le_bytes_of(&values) }
        })
        .collect();
    write_gguf(&meta, &tensors).unwrap()
}
