//! Anthropic `/v1/messages`.

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bfi_runtime::{content_text, to_chat_messages, ChatMessage, OfferedTools};
use serde_json::{json, Value};

use super::{chat_answer, tool_calls, Answer, ApiError, Chat, ChatWriters};
use super::requests::{sample_params, AnthropicRequest};
use crate::streaming::{
    anthropic_envelope, anthropic_message_end, anthropic_message_start, content_block_start, content_block_stop, stream_headers,
    Usage, Wire,
};
use crate::AppState;

pub async fn v1_messages(State(state): State<AppState>, Json(req): Json<AnthropicRequest>) -> Answer {
    refuse_structured_output(&req)?;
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
    // The Messages API has no seed.
    let params = sample_params(req.max_tokens, req.temperature, None)?;
    let chat = Chat {
        model: &req.model,
        messages,
        params,
        stream: req.stream,
        tools: req.tools.as_ref(),
        tool_choice: req.tool_choice.as_ref(),
    };
    chat_answer(&state, chat, ChatWriters { wire: Wire::Anthropic, streamed: sse_anthropic, whole: anthropic_message }).await
}

/// A schema the decoder does not enforce is a 400, never an answer that ignores it.
fn refuse_structured_output(req: &AnthropicRequest) -> Result<(), ApiError> {
    let format = req.output_config.as_ref().and_then(|config| config.get("format")).filter(|format| !format.is_null());
    let asked = match (format, &req.output_format) {
        (Some(_), _) => "output_config.format",
        (None, Some(_)) => "output_format",
        (None, None) => return Ok(()),
    };
    Err(ApiError::BadRequest(format!("unsupported {asked}: structured output is not enforced yet")))
}

fn anthropic_message(model: &str, text: &str, tools: Option<&OfferedTools>, usage: Usage) -> Value {
    match tool_calls(text, tools) {
        Some(calls) => {
            let content: Vec<Value> = calls.iter().map(|c| c.anthropic_json()).collect();
            anthropic_envelope(model, json!(content), Some("tool_use"), usage)
        }
        None => anthropic_envelope(model, json!([{ "type": "text", "text": text }]), Some(usage.stop_reason()), usage),
    }
}

/// Anthropic Messages streaming events (not OpenAI SSE) for an answer known only once
/// finished (tools enabled).
fn sse_anthropic(model: &str, text: &str, tools: Option<&OfferedTools>, usage: Usage) -> Response {
    (stream_headers(Wire::Anthropic.content_type()), anthropic_sse_body(model, text, tools, usage)).into_response()
}

/// Tool-use blocks when the text is a tool call, else the frames of a live text stream.
fn anthropic_sse_body(model: &str, text: &str, tools: Option<&OfferedTools>, usage: Usage) -> String {
    match tool_calls(text, tools) {
        Some(calls) => anthropic_sse_tool_use(model, &calls, usage),
        None => Wire::Anthropic.whole(model, text, usage),
    }
}

fn anthropic_sse_tool_use(model: &str, calls: &[bfi_runtime::ParsedToolCall], usage: Usage) -> String {
    let mut body = anthropic_message_start(model, usage.prompt_tokens);
    for (i, c) in calls.iter().enumerate() {
        body.push_str(&content_block_start(i, &c.anthropic_json()));
        body.push_str(&content_block_stop(i));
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
        let body = anthropic_sse_body("m", "hello", None, Usage::default());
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
        let v = anthropic_message("m", r#"{"name":"lookup","arguments":{}}"#, Some(&OfferedTools::default()), Usage::default());
        assert_eq!(v["stop_reason"], "tool_use");
        assert_eq!(v["content"][0]["type"], "tool_use");
        assert_eq!(v["content"][0]["name"], "lookup");
    }

    #[tokio::test]
    async fn regression_a_tools_on_messages_stream_without_a_tool_call_is_shaped_like_a_plain_stream() {
        let usage = Usage::counts(6, 2);
        let res = sse_anthropic("m", "hello", Some(&OfferedTools::default()), usage);
        same_frames_as_a_live_stream(Wire::Anthropic, res, "hello", usage).await;
    }

    #[test]
    fn a_tool_use_stream_carries_the_token_counts() {
        let usage = Usage::counts(6, 3);
        let body = anthropic_sse_body("m", r#"{"name":"lookup","arguments":{}}"#, Some(&OfferedTools::default()), usage);
        assert!(body.contains(r#""input_tokens":6"#), "{body}");
        assert!(body.contains(r#""output_tokens":3"#), "{body}");
        assert!(body.contains("tool_use"));
    }

    #[tokio::test]
    async fn regression_anthropic_responses_report_the_real_token_counts() {
        use crate::test_support::{assert_usage, serving};
        let state = serving(&["Hel", "lo"]);
        let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let v = assert_usage(&state, "/v1/messages", body, &[("/usage/input_tokens", 7), ("/usage/output_tokens", 2)]).await;
        assert_eq!(v["content"][0]["text"], "Hello");
        assert_eq!(v["stop_reason"], "end_turn");
    }
}
