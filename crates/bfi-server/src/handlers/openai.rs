//! OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`.

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bfi_runtime::openai::{chunk_value, completion_value, tool_calls_value};
use bfi_runtime::{apply_tools, content_text, parse_tool_calls, prepend_tools_block, to_chat_messages};
use serde_json::{json, Value};

use super::bad_request;
use super::constraint::{apply_output_constraint, parse_output_constraint};
use super::engine::{embed_texts, generate, now_secs};
use super::requests::{sample_params, ChatCompletionRequest, CompletionRequest, EmbeddingsRequest};
use crate::streaming::{self, sse, sse_done, stream_headers, Prompt, Usage, Wire};
use crate::AppState;

pub async fn v1_embeddings(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingsRequest>,
) -> Response {
    let model = req.model.clone();
    let texts = req.input.texts();
    match embed_texts(&state, model, texts).await {
        Ok((name, vectors, tokens)) => Json(openai_embeddings(&name, &vectors, tokens)).into_response(),
        Err(err) => err.into_response(),
    }
}

pub async fn v1_chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let constraint = match parse_output_constraint(
        req.response_format.as_ref(),
        req.grammar.as_deref(),
    ) {
        Ok(c) => c,
        Err(msg) => return bad_request(msg),
    };
    let model = req.model.clone();
    let mut params = sample_params(req.max_tokens, req.temperature);
    apply_output_constraint(&mut params, constraint, req.grammar.as_deref());
    let (tools, tools_on) = match apply_tools(&mut params, req.tools.as_ref(), req.tool_choice.as_ref()) {
        Ok(v) => v,
        Err(msg) => return bad_request(msg),
    };
    let mut messages = to_chat_messages(&req.messages);
    prepend_tools_block(&mut messages, &tools, &params.tool_choice);
    if req.stream && !tools_on {
        return streaming::respond(&state, &model, Prompt::Chat(messages), params, Wire::OpenAiChat).await;
    }
    match generate(&state, &model, Prompt::Chat(messages), params).await {
        Ok(g) => {
            if req.stream {
                sse_chat(&g.name, &g.text, tools_on, g.usage)
            } else {
                Json(openai_chat(&g.name, &g.text, tools_on, g.usage)).into_response()
            }
        }
        Err(err) => err.into_response(),
    }
}

pub async fn v1_completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let model = req.model.clone();
    let prompt = content_text(&req.prompt);
    let params = sample_params(req.max_tokens, req.temperature);
    if req.stream {
        return streaming::respond(&state, &model, Prompt::Raw(prompt), params, Wire::OpenAiCompletion).await;
    }
    match generate(&state, &model, Prompt::Raw(prompt), params).await {
        Ok(g) => Json(json!({
            "id": "cmpl-bfi",
            "object": "text_completion",
            "created": now_secs(),
            "model": g.name,
            "choices": [{ "text": g.text, "index": 0, "finish_reason": "stop" }],
            "usage": g.usage.openai()
        }))
        .into_response(),
        Err(err) => err.into_response(),
    }
}

/// `tokens`: the tokens the embeddings read, all of them prompt tokens.
fn openai_embeddings(model: &str, vectors: &[Vec<f32>], tokens: usize) -> Value {
    json!({
        "object": "list",
        "data": vectors
            .iter()
            .enumerate()
            .map(|(i, embedding)| {
                json!({
                    "object": "embedding",
                    "embedding": embedding,
                    "index": i,
                })
            })
            .collect::<Vec<_>>(),
        "model": model,
        "usage": { "prompt_tokens": tokens, "total_tokens": tokens },
    })
}

fn openai_chat(model: &str, text: &str, tools_on: bool, usage: Usage) -> Value {
    let calls = if tools_on { parse_tool_calls(text) } else { None };
    match calls {
        Some(calls) => completion_value(
            "chatcmpl-bfi",
            now_secs(),
            model,
            None,
            Some(&calls),
            "tool_calls",
            usage.openai(),
        ),
        None => completion_value("chatcmpl-bfi", now_secs(), model, Some(text), None, "stop", usage.openai()),
    }
}

/// A streamed chat answer known only once finished (tools enabled): one tool-calls
/// chunk, or else the same frames as a live text stream.
fn sse_chat(model: &str, text: &str, tools_on: bool, usage: Usage) -> Response {
    let calls = if tools_on { parse_tool_calls(text) } else { None };
    let body = match calls {
        Some(calls) => {
            let chunk = chunk_value(
                "chatcmpl-bfi",
                now_secs(),
                model,
                json!({ "role": "assistant", "content": null, "tool_calls": tool_calls_value(&calls) }),
                Some("tool_calls"),
            );
            format!("{}{}", sse(&chunk), sse_done())
        }
        None => Wire::OpenAiChat.whole(model, text, usage),
    };
    (stream_headers(Wire::OpenAiChat.content_type()), body).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::tests::same_frames_as_a_live_stream;
    use bfi_runtime::{SampleParams, ToolChoice};

    #[test]
    fn openai_embeddings_shape() {
        let v = openai_embeddings("m", &[vec![0.5_f32, 1.0]], 0);
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["object"], "embedding");
        assert_eq!(v["data"][0]["index"], 0);
        assert!(v["data"][0]["embedding"].is_array());
        assert_eq!(v["data"][0]["embedding"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn apply_tools_required_sets_json_object() {
        let mut p = SampleParams::default();
        let tools = json!([{"type":"function","function":{"name":"lookup","parameters":{}}}]);
        let (parsed, on) = apply_tools(&mut p, Some(&tools), Some(&json!("required"))).unwrap();
        assert!(on);
        assert_eq!(parsed[0].name, "lookup");
        assert!(p.json_object);
        assert_eq!(p.tool_choice, ToolChoice::Required);
        assert_eq!(p.tool_names, vec!["lookup".to_string()]);
    }

    #[test]
    fn apply_tools_required_without_tools_errors() {
        let mut p = SampleParams::default();
        let err = apply_tools(&mut p, None, Some(&json!("required"))).unwrap_err();
        assert!(err.contains("required"), "{err}");
    }

    #[test]
    fn openai_chat_emits_tool_calls() {
        let v = openai_chat("m", r#"{"name":"lookup","arguments":{"q":1}}"#, true, Usage::default());
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        assert!(v["choices"][0]["message"]["content"].is_null());
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup");
    }

    #[tokio::test]
    async fn regression_a_tools_on_chat_stream_without_a_tool_call_is_shaped_like_a_plain_stream() {
        let usage = Usage { prompt_tokens: 6, completion_tokens: 2 };
        let res = sse_chat("m", "hello", true, usage);
        same_frames_as_a_live_stream(Wire::OpenAiChat, res, "hello", usage).await;
    }

    #[tokio::test]
    async fn regression_openai_responses_report_the_real_token_counts() {
        use crate::engine_port::scripted::{post, serving};
        let state = serving(&["Hel", "lo"]);
        let msgs = r#""messages":[{"role":"user","content":"hi"}]"#;
        let (status, body) = post(&state, "/v1/chat/completions", &format!("{{{msgs}}}")).await;
        assert_eq!(status, axum::http::StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "Hello");
        assert_eq!((v["usage"]["prompt_tokens"].as_u64(), v["usage"]["completion_tokens"].as_u64()), (Some(7), Some(2)));

        let (_, body) = post(&state, "/v1/completions", r#"{"prompt":"hi"}"#).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!((v["usage"]["prompt_tokens"].as_u64(), v["usage"]["completion_tokens"].as_u64()), (Some(7), Some(2)));

        // The scripted engine reads one token per word.
        let (_, body) = post(&state, "/v1/embeddings", r#"{"input":["one two","three"]}"#).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!((v["usage"]["prompt_tokens"].as_u64(), v["usage"]["total_tokens"].as_u64()), (Some(3), Some(3)));

        // A streamed chat goes through the same engine: its text, then its counts.
        let (_, body) = post(&state, "/v1/chat/completions", &format!("{{{msgs},\"stream\":true}}")).await;
        let frames = crate::streaming::wire::tests::frames(Wire::OpenAiChat, &body);
        assert_eq!(crate::streaming::wire::tests::text_of(Wire::OpenAiChat, &frames), "Hello");
    }
}
