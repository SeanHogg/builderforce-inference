//! OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`.

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bfi_runtime::openai::{completion_value, tool_calls_value};
use bfi_runtime::{apply_output_constraint, content_text, mark_cut, parse_output_constraint, to_chat_messages, OfferedTools};
use serde_json::{json, Value};

use super::{answer, chat_answer, tool_calls, Answer, ApiError, Chat, ChatWriters};
use super::engine::embed_texts;
use super::requests::{sample_params, ChatCompletionRequest, CompletionRequest, EmbeddingsRequest};
use crate::streaming::{
    chat_chunk, chat_id_created, completion_envelope, sse, sse_done, stream_headers, Prompt, Usage, Wire,
};
use crate::AppState;

pub async fn v1_embeddings(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingsRequest>,
) -> Answer {
    let (name, vectors, tokens, cut) = embed_texts(&state, req.model.clone(), req.input.texts()).await?;
    let mut body = openai_embeddings(&name, &vectors, tokens);
    mark_cut(&mut body, &cut);
    Ok(Json(body).into_response())
}

pub async fn v1_chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Answer {
    let constraint =
        parse_output_constraint(req.response_format.as_ref(), req.grammar.as_deref()).map_err(ApiError::BadRequest)?;
    let mut params = sample_params(req.max_tokens, req.temperature, req.seed.as_ref())?;
    apply_output_constraint(&mut params, constraint, req.grammar.as_deref());
    let chat = Chat {
        model: &req.model,
        messages: to_chat_messages(&req.messages),
        params,
        stream: req.stream,
        tools: req.tools.as_ref(),
        tool_choice: req.tool_choice.as_ref(),
    };
    chat_answer(&state, chat, ChatWriters { wire: Wire::OpenAiChat, streamed: sse_chat, whole: openai_chat }).await
}

pub async fn v1_completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Answer {
    let constraint =
        parse_output_constraint(req.response_format.as_ref(), req.grammar.as_deref()).map_err(ApiError::BadRequest)?;
    let prompt = Prompt::Raw(content_text(&req.prompt));
    let mut params = sample_params(req.max_tokens, req.temperature, req.seed.as_ref())?;
    apply_output_constraint(&mut params, constraint, req.grammar.as_deref());
    answer(&state, &req.model, prompt, params, req.stream, Wire::OpenAiCompletion, |g| {
        Json(completion_envelope(&g.name, &g.text, Some(g.usage.finish.as_str()), Some(g.usage))).into_response()
    })
    .await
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
        "usage": Usage::counts(tokens, 0).openai_prompt_only(),
    })
}

fn openai_chat(model: &str, text: &str, tools: Option<&OfferedTools>, usage: Usage) -> Value {
    let (id, created) = chat_id_created();
    usage.with_extras(match tool_calls(text, tools) {
        Some(calls) => completion_value(id, created, model, None, Some(&calls), "tool_calls", usage.openai()),
        None => completion_value(id, created, model, Some(text), None, usage.finish.as_str(), usage.openai()),
    })
}

/// A streamed chat answer known only once finished (tools enabled): one tool-calls
/// chunk, or else the same frames as a live text stream.
fn sse_chat(model: &str, text: &str, tools: Option<&OfferedTools>, usage: Usage) -> Response {
    let body = match tool_calls(text, tools) {
        Some(calls) => {
            let delta = json!({ "role": "assistant", "content": null, "tool_calls": tool_calls_value(&calls) });
            format!("{}{}", sse(&usage.with_extras(chat_chunk(model, delta, Some("tool_calls")))), sse_done())
        }
        None => Wire::OpenAiChat.whole(model, text, usage),
    };
    (stream_headers(Wire::OpenAiChat.content_type()), body).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::tests::same_frames_as_a_live_stream;
    use bfi_runtime::{apply_tools, SampleParams, ToolChoice};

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
        let v = openai_chat("m", r#"{"name":"lookup","arguments":{"q":1}}"#, Some(&OfferedTools::default()), Usage::default());
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        assert!(v["choices"][0]["message"]["content"].is_null());
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup");
    }

    /// The request's own schema decides how an argument is read, from the route to the body.
    #[tokio::test]
    async fn regression_a_string_argument_that_looks_like_json_stays_text() {
        use crate::test_support::{post, serving};
        let state = serving(&[concat!(
            "<tool_call>write<arg_key>content</arg_key><arg_value>{\"b\":1,\"a\":2}</arg_value>",
            "<arg_key>mode</arg_key><arg_value>5</arg_value></tool_call>"
        )]);
        let request = json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [{ "type": "function", "function": { "name": "write", "parameters": {
                "type": "object",
                "properties": { "content": { "type": "string" }, "mode": { "type": "integer" } }
            } } }]
        });
        let (_, body) = post(&state, "/v1/chat/completions", &request.to_string()).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        let call = &v["choices"][0]["message"]["tool_calls"][0]["function"];
        assert_eq!(call["name"], "write", "{body}");
        let arguments: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(arguments, json!({ "content": "{\"b\":1,\"a\":2}", "mode": 5 }));
    }

    #[tokio::test]
    async fn regression_a_tools_on_chat_stream_without_a_tool_call_is_shaped_like_a_plain_stream() {
        let usage = Usage::counts(6, 2);
        let res = sse_chat("m", "hello", Some(&OfferedTools::default()), usage);
        same_frames_as_a_live_stream(Wire::OpenAiChat, res, "hello", usage).await;
    }

    #[tokio::test]
    async fn regression_openai_responses_report_the_real_token_counts() {
        use crate::test_support::{assert_usage, post, serving};
        let state = serving(&["Hel", "lo"]);
        let counts = [("/usage/prompt_tokens", 7), ("/usage/completion_tokens", 2)];
        let msgs = r#""messages":[{"role":"user","content":"hi"}]"#;
        let v = assert_usage(&state, "/v1/chat/completions", &format!("{{{msgs}}}"), &counts).await;
        assert_eq!(v["choices"][0]["message"]["content"], "Hello");
        let v = assert_usage(&state, "/v1/completions", r#"{"prompt":"hi"}"#, &counts).await;
        assert_eq!(v["choices"][0]["text"], "Hello");

        // The scripted engine reads one token per word.
        let embedded = [("/usage/prompt_tokens", 3), ("/usage/total_tokens", 3)];
        assert_usage(&state, "/v1/embeddings", r#"{"input":["one two","three"]}"#, &embedded).await;

        // A streamed chat goes through the same engine: its text, then its counts.
        let (_, body) = post(&state, "/v1/chat/completions", &format!("{{{msgs},\"stream\":true}}")).await;
        let frames = crate::streaming::wire::tests::frames(Wire::OpenAiChat, &body);
        assert_eq!(crate::streaming::wire::tests::text_of(Wire::OpenAiChat, &frames), "Hello");
    }

    #[tokio::test]
    async fn regression_a_streamed_completion_chunk_carries_created() {
        let state = crate::test_support::serving(&["Hel", "lo"]);
        let (_, body) = crate::test_support::post(&state, "/v1/completions", r#"{"prompt":"hi","stream":true}"#).await;
        let frames = crate::streaming::wire::tests::frames(Wire::OpenAiCompletion, &body);
        assert_eq!(crate::streaming::wire::tests::text_of(Wire::OpenAiCompletion, &frames), "Hello");
        for f in &frames {
            assert_eq!(f["object"], "text_completion", "{f}");
            assert!(f["created"].is_u64(), "every streamed completion chunk carries created: {f}");
        }
    }
}
