//! OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`.

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bfi_runtime::openai::{chunk_value, completion_value, tool_calls_value, usage_value};
use bfi_runtime::{apply_tools, content_text, parse_tool_calls, prepend_tools_block, to_chat_messages};
use serde_json::{json, Value};

use super::bad_request;
use super::constraint::{apply_output_constraint, parse_output_constraint};
use super::engine::{embed_texts, generate, now_secs};
use super::requests::{sample_params, ChatCompletionRequest, CompletionRequest, EmbeddingsRequest};
use crate::streaming::{self, stream_headers, Prompt, Usage, Wire};
use crate::AppState;

pub async fn v1_embeddings(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingsRequest>,
) -> Response {
    let model = req.model.clone();
    let texts = req.input.texts();
    match embed_texts(&state, model, texts).await {
        Ok((name, vectors)) => Json(openai_embeddings(&name, &vectors)).into_response(),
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
                Json(openai_chat(&g.name, &g.text, tools_on)).into_response()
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
            "usage": dummy_usage()
        }))
        .into_response(),
        Err(err) => err.into_response(),
    }
}

fn dummy_usage() -> Value {
    usage_value(0, 0)
}

fn openai_embeddings(model: &str, vectors: &[Vec<f32>]) -> Value {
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
        "usage": { "prompt_tokens": 0, "total_tokens": 0 },
    })
}

fn openai_chat(model: &str, text: &str, tools_on: bool) -> Value {
    let calls = if tools_on { parse_tool_calls(text) } else { None };
    match calls {
        Some(calls) => completion_value(
            "chatcmpl-bfi",
            now_secs(),
            model,
            None,
            Some(&calls),
            "tool_calls",
            dummy_usage(),
        ),
        None => completion_value("chatcmpl-bfi", now_secs(), model, Some(text), None, "stop", dummy_usage()),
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
            format!("data: {chunk}\n\ndata: [DONE]\n\n")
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
        let v = openai_embeddings("m", &[vec![0.5_f32, 1.0]]);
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
        let v = openai_chat("m", r#"{"name":"lookup","arguments":{"q":1}}"#, true);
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
}
