//! Anthropic `/v1/messages`.

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bfi_runtime::{apply_tools, content_text, parse_tool_calls, prepend_tools_block, to_chat_messages, ChatMessage};
use serde_json::{json, Value};

use super::bad_request;
use super::engine::generate;
use super::requests::{sample_params, AnthropicRequest};
use crate::streaming::{
    self, anthropic_envelope, anthropic_message_end, anthropic_message_start, event, stream_headers, Prompt, Usage, Wire,
};
use crate::AppState;

pub async fn v1_messages(State(state): State<AppState>, Json(req): Json<AnthropicRequest>) -> Response {
    let model = req.model.clone();
    let mut messages = Vec::new();
    if let Some(system) = req.system.as_ref() {
        let text = content_text(system);
        if !text.is_empty() {
            messages.push(ChatMessage {
                role: "system".into(),
                content: text,
            });
        }
    }
    messages.extend(to_chat_messages(&req.messages));
    let mut params = sample_params(req.max_tokens, req.temperature);
    let (tools, tools_on) = match apply_tools(&mut params, req.tools.as_ref(), req.tool_choice.as_ref()) {
        Ok(v) => v,
        Err(msg) => return bad_request(msg),
    };
    prepend_tools_block(&mut messages, &tools, &params.tool_choice);
    if req.stream && !tools_on {
        return streaming::respond(&state, &model, Prompt::Chat(messages), params, Wire::Anthropic).await;
    }
    match generate(&state, &model, Prompt::Chat(messages), params).await {
        Ok(g) => {
            if req.stream {
                sse_anthropic(&g.name, &g.text, tools_on, g.usage)
            } else {
                Json(anthropic_message(&g.name, &g.text, tools_on, g.usage)).into_response()
            }
        }
        Err(err) => err.into_response(),
    }
}

fn anthropic_message(model: &str, text: &str, tools_on: bool, usage: Usage) -> Value {
    if tools_on {
        if let Some(calls) = parse_tool_calls(text) {
            let content: Vec<Value> = calls.iter().map(|c| c.anthropic_json()).collect();
            return anthropic_envelope(model, json!(content), Some("tool_use"), usage);
        }
    }
    anthropic_envelope(model, json!([{ "type": "text", "text": text }]), Some("end_turn"), usage)
}

/// Anthropic Messages streaming events (not OpenAI SSE) for an answer known only once
/// finished (tools enabled).
fn sse_anthropic(model: &str, text: &str, tools_on: bool, usage: Usage) -> Response {
    (stream_headers(Wire::Anthropic.content_type()), anthropic_sse_body(model, text, tools_on, usage)).into_response()
}

/// Tool-use blocks when the text is a tool call, else the frames of a live text stream.
fn anthropic_sse_body(model: &str, text: &str, tools_on: bool, usage: Usage) -> String {
    if tools_on {
        if let Some(calls) = parse_tool_calls(text) {
            return anthropic_sse_tool_use(model, &calls, usage);
        }
    }
    Wire::Anthropic.whole(model, text, usage)
}

fn anthropic_sse_tool_use(model: &str, calls: &[bfi_runtime::ParsedToolCall], usage: Usage) -> String {
    let mut body = anthropic_message_start(model, usage.prompt_tokens);
    for (i, c) in calls.iter().enumerate() {
        let block_start = json!({
            "type": "content_block_start",
            "index": i,
            "content_block": c.anthropic_json()
        });
        body.push_str(&event("content_block_start", &block_start));
        body.push_str(&event("content_block_stop", &json!({ "type": "content_block_stop", "index": i })));
    }
    body.push_str(&anthropic_message_end("tool_use", usage));
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::tests::same_frames_as_a_live_stream;

    #[test]
    fn anthropic_sse_has_event_types() {
        let body = anthropic_sse_body("m", "hello", false, Usage::default());
        assert!(body.contains("event: message_start"));
        assert!(body.contains("event: content_block_start"));
        assert!(body.contains("event: content_block_delta"));
        assert!(body.contains("event: content_block_stop"));
        assert!(body.contains("event: message_delta"));
        assert!(body.contains("event: message_stop"));
        assert!(body.contains("hello"));
        assert!(body.contains("text_delta"));
    }

    #[test]
    fn content_text_tool_use_and_result() {
        let use_block = json!([{
            "type": "tool_use",
            "id": "tu_1",
            "name": "lookup",
            "input": { "q": "hi" }
        }]);
        let got = content_text(&use_block);
        assert!(got.contains("tool_use"));
        assert!(got.contains("lookup"));

        let result_block = json!([{
            "type": "tool_result",
            "tool_use_id": "tu_1",
            "content": "ok"
        }]);
        let got = content_text(&result_block);
        assert!(got.contains("tool_result"));
        assert!(got.contains("ok"));
    }

    #[test]
    fn anthropic_message_emits_tool_use() {
        let v = anthropic_message("m", r#"{"name":"lookup","arguments":{}}"#, true, Usage::default());
        assert_eq!(v["stop_reason"], "tool_use");
        assert_eq!(v["content"][0]["type"], "tool_use");
        assert_eq!(v["content"][0]["name"], "lookup");
    }

    #[tokio::test]
    async fn regression_a_tools_on_messages_stream_without_a_tool_call_is_shaped_like_a_plain_stream() {
        let usage = Usage { prompt_tokens: 6, completion_tokens: 2 };
        let res = sse_anthropic("m", "hello", true, usage);
        same_frames_as_a_live_stream(Wire::Anthropic, res, "hello", usage).await;
    }

    #[test]
    fn a_tool_use_stream_carries_the_token_counts() {
        let usage = Usage { prompt_tokens: 6, completion_tokens: 3 };
        let body = anthropic_sse_body("m", r#"{"name":"lookup","arguments":{}}"#, true, usage);
        assert!(body.contains(r#""input_tokens":6"#), "{body}");
        assert!(body.contains(r#""output_tokens":3"#), "{body}");
        assert!(body.contains("tool_use"));
    }

    #[tokio::test]
    async fn regression_anthropic_responses_report_the_real_token_counts() {
        use crate::engine_port::scripted::{post, serving};
        let state = serving(&["Hel", "lo"]);
        let (status, body) = post(&state, "/v1/messages", r#"{"messages":[{"role":"user","content":"hi"}]}"#).await;
        assert_eq!(status, axum::http::StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["content"][0]["text"], "Hello");
        assert_eq!(v["stop_reason"], "end_turn");
        assert_eq!((v["usage"]["input_tokens"].as_u64(), v["usage"]["output_tokens"].as_u64()), (Some(7), Some(2)));
    }
}
