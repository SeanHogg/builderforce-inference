//! Prompts and bodies the server refuses: whose fault they are shows in the status.

use bfi_gguf::MetaValue;
use bfi_runtime::PromptError;

use crate::engine_port::scripted::Scripted;
use crate::test_support::{post, serving, serving_engine};

use super::toy_model::{byte_level_letters, letters, serve, strings};
use super::*;

/// Every route that runs text through the engine, streamed and whole.
const PROMPTS: [(&str, &str); 9] = [
    ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}]}"#),
    ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#),
    ("/v1/completions", r#"{"prompt":"hi"}"#),
    ("/v1/completions", r#"{"prompt":"hi","stream":true}"#),
    ("/v1/messages", r#"{"messages":[{"role":"user","content":"hi"}]}"#),
    ("/v1/messages", r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#),
    ("/api/chat", r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#),
    ("/api/generate", r#"{"prompt":"hi"}"#),
    ("/v1/embeddings", r#"{"input":"hi"}"#),
];

/// Every route answers 400 to a prompt refused with `refusal`, with `says` in the body.
async fn assert_refused(refusal: fn() -> PromptError, says: &[&str]) {
    let state = serving_engine(Scripted { refuse: Some(refusal), ..Scripted::saying(&["a"], 3) });
    for (route, body) in PROMPTS {
        let (status, text) = post(&state, route, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{route} {body}: {text}");
        for part in says {
            assert!(text.contains(part), "{route} {body}: {text}");
        }
    }
}

#[tokio::test]
async fn regression_a_prompt_over_the_context_is_a_400_with_both_numbers() {
    assert_refused(|| PromptError::OverContext { tokens: 4097, n_ctx: 4096 }, &["context_exceeded", "4097", "4096"]).await;
}

#[tokio::test]
async fn regression_a_prompt_the_tokenizer_cannot_take_is_a_400() {
    assert_refused(|| PromptError::Tokenize(anyhow::anyhow!("no vocab entry for byte 0x3F")), &["no vocab entry for byte 0x3F"]).await;
}

#[tokio::test]
async fn regression_a_conversation_the_template_refuses_is_a_400_with_its_reason() {
    // regression: a 200 with the answer to another prompt.
    let template = "{{ raise_exception('roles must alternate') }}";
    let state = serving_engine(Scripted { template, ..Scripted::saying(&["a"], 3) });
    let chats: Vec<_> = PROMPTS.iter().filter(|(_, body)| body.contains("messages")).collect();
    assert_eq!(chats.len(), 5);
    for (route, body) in chats {
        let (status, text) = post(&state, route, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{route} {body}: {text}");
        assert!(text.contains("prompt_refused: ") && text.contains("roles must alternate"), "{route} {body}: {text}");
    }
}

/// The status every route answers a prompt with, which must be the same, over a real engine
/// with the tokenizer keys `tokenizer`; `says` is in each body.
async fn assert_all(tokenizer: &[(&str, MetaValue)], prompt: &str, status: StatusCode, says: &str) {
    let (state, _dir) = serve(tokenizer);
    for (route, body) in PROMPTS {
        let (got, text) = post(&state, route, &body.replace("hi", prompt)).await;
        assert_eq!(got, status, "{route} {body}: {text}");
        assert!(text.contains(says), "{route} {body}: {text}");
    }
}

/// The key that makes a vocabulary byte-level.
fn gpt2() -> (&'static str, MetaValue) {
    ("model", MetaValue::String("gpt2".into()))
}

#[tokio::test]
async fn regression_a_text_the_vocabulary_has_no_token_for_is_a_400() {
    // regression: a 500. Neither vocabulary has a token for the byte, or an unknown token.
    let plain = ("tokens", strings(letters(' ', '\n')));
    let byte_level = ("tokens", strings(byte_level_letters()));
    for tokenizer in [vec![plain], vec![gpt2(), byte_level]] {
        assert_all(&tokenizer, "é", StatusCode::BAD_REQUEST, "no vocab entry for byte 0xC3").await;
    }
}

#[tokio::test]
async fn regression_a_file_not_for_embedding_is_a_422_there_and_still_chats() {
    // regression: a file that names a chat's end token for its embeddings answered with vectors
    // read at the wrong place.
    let mut words = byte_level_letters();
    words.push("<|im_end|>".into());
    let eos = ("eos_token_id", MetaValue::U32(words.len() as u32 - 1));
    let chat = [gpt2(), ("tokens", strings(words)), eos];
    let embedding = [&chat[..], &[("qwen3.pooling_type", MetaValue::U32(3))]].concat();
    for (file, status) in [(&chat[..], StatusCode::OK), (&embedding[..], StatusCode::UNPROCESSABLE_ENTITY)] {
        let (state, _dir) = serve(file);
        let (got, text) = post(&state, "/v1/embeddings", r#"{"input":"hi"}"#).await;
        assert_eq!((got, text.contains("embedding_refused: ")), (status, status != StatusCode::OK), "{text}");
        let (got, text) = post(&state, "/v1/completions", r#"{"prompt":"hi","max_tokens":2}"#).await;
        assert_eq!(got, StatusCode::OK, "{text}");
    }
}

#[tokio::test]
async fn regression_a_model_in_other_weights_than_its_recipes_is_a_422_there_and_still_chats() {
    // regression: an F32 file of Qwen3-Embedding 0.6B answered with vectors. The toy is all F32.
    let text = |v: &str| MetaValue::String(v.into());
    let mut words = byte_level_letters();
    // The vocabulary holds the model's end token.
    words.resize(151_644, "x".into());
    let file = [
        gpt2(),
        ("tokens", strings(words)),
        ("eos_token_id", MetaValue::U32(151_643)),
        ("general.basename", text("qwen3-embedding")),
        ("general.size_label", text("0.6B")),
    ];
    let (state, _dir) = serve(&file);
    let (got, body) = post(&state, "/v1/embeddings", r#"{"input":"hi"}"#).await;
    assert_eq!(got, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert!(body.contains("embedding_refused: ") && body.contains("Q8_0"), "{body}");
    let (got, body) = post(&state, "/v1/completions", r#"{"prompt":"hi","max_tokens":2}"#).await;
    assert_eq!(got, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn regression_a_broken_tokenizer_in_the_model_file_is_not_a_400() {
    // An unknown token past the vocabulary, which was a panic.
    let unk = ("unknown_token_id", MetaValue::U32(9_999));
    let plain = ("tokens", strings(letters(' ', '\n')));
    assert_all(&[plain, unk], "é", StatusCode::INTERNAL_SERVER_ERROR, "not in the vocabulary").await;
    // A merge whose result is no token.
    let (tokens, merges) = (("tokens", strings(byte_level_letters())), ("merges", strings(vec!["h i".into()])));
    assert_all(&[gpt2(), tokens, merges], "hi", StatusCode::INTERNAL_SERVER_ERROR, "the result of a merge").await;
    // No vocabulary at all: the model does not load.
    assert_all(&[gpt2()], "hi", StatusCode::SERVICE_UNAVAILABLE, "no model loaded").await;
}

/// axum's default for a JSON body: the longest prompt a request can carry.
#[tokio::test]
async fn a_body_over_two_mebibytes_is_a_413() {
    let state = serving(&["a"]);
    let body_of = |bytes: usize| {
        let empty = r#"{"prompt":"","stream":false}"#;
        empty.replacen(r#":"""#, &format!(r#":"{}""#, "a".repeat(bytes - empty.len())), 1)
    };
    let largest = body_of(2 << 20);
    assert_eq!(largest.len(), 2 << 20);
    assert_eq!(post(&state, "/api/generate", &largest).await.0, StatusCode::OK);
    assert_eq!(post(&state, "/api/generate", &body_of((2 << 20) + 1)).await.0, StatusCode::PAYLOAD_TOO_LARGE);
}
