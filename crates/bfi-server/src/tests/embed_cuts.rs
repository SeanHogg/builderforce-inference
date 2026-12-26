//! `/v1/embeddings` cuts and counts as the engine it serves does, and says what it left out.

use bfi_gguf::MetaValue;
use bfi_runtime::Engine;
use serde_json::{json, Value};

use crate::test_support::post;

use super::toy_model::{byte_level_letters, serve, strings, CTX};
use super::*;

/// The keys of a model that reads a token a letter and names an end token.
fn letter_model() -> [(&'static str, MetaValue); 3] {
    let mut words = byte_level_letters();
    words.push("<|endoftext|>".into());
    let eos = ("eos_token_id", MetaValue::U32(words.len() as u32 - 1));
    [("model", MetaValue::String("gpt2".into())), ("tokens", strings(words)), eos]
}

#[tokio::test]
async fn regression_embed_counted_still_answers_the_count_read() {
    // regression: reporting cuts changed the public `embed_counted` from a count to the input.
    let (_state, dir) = serve(&letter_model());
    let engine = Engine::load(dir.path().join("toy.gguf")).unwrap();
    let text = "a".repeat(100);
    let (vector, read): (Vec<f32>, usize) = engine.embed_counted(&text).unwrap();
    let (same, input) = engine.embed_counted_cut(&text).unwrap();
    assert_eq!((read, input.ids.len(), input.cut), (CTX, CTX, 101 - CTX));
    assert_eq!(vector, same);
    assert_eq!(vector, engine.embed(&text).unwrap());
}

#[tokio::test]
async fn regression_a_cut_input_is_marked_and_usage_counts_what_the_engine_read() {
    // regression: the end of a long text was left out of its vector and nothing said so.
    let (state, dir) = serve(&letter_model());
    // A token a letter and the end token: two under the context, at it, and one and many over.
    let texts = [CTX - 2, CTX - 1, CTX, 100].map(|letters| "a".repeat(letters));

    let (status, body) = post(&state, "/v1/embeddings", &json!({ "input": &texts }).to_string()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let response: Value = serde_json::from_str(&body).unwrap();

    let marks: Vec<_> = response["data"].as_array().unwrap().iter().map(|d| d["cut_tokens"].as_u64()).collect();
    assert_eq!(marks, [None, None, Some(1), Some(37)]);
    let engine = Engine::load(dir.path().join("toy.gguf")).unwrap();
    let read: Vec<usize> = texts.iter().map(|t| engine.embed_counted(t).unwrap().1).collect();
    assert_eq!(read, [CTX - 1, CTX, CTX, CTX]);
    let tokens = read.iter().sum::<usize>();
    assert_eq!(response["usage"], json!({ "prompt_tokens": tokens, "total_tokens": tokens }));
}
