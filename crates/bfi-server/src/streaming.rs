//! `stream: true` as a real stream (INF-G021): text goes out as the engine generates it
//! ([`bfi_runtime::Engine::generate_text_stream`]), so the HTTP time to first token is
//! the engine's, not the whole generation's.
//!
//! One [`Wire`] per API spells the frames (OpenAI chat / completion SSE, Anthropic
//! Messages events, Ollama NDJSON). A request with tools enabled is still answered from
//! the finished text: a tool call is only known once it has been parsed whole.

use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};

use axum::body::Body;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use bfi_runtime::openai::chunk_value;
use bfi_runtime::{render_prompt, ChatMessage, SampleParams};
use serde_json::json;
use tokio::sync::{mpsc, oneshot};

use crate::handlers::{ensure_loaded, now_secs, ApiError};
use crate::AppState;

/// What the model is given: chat messages through its template, or a raw prompt.
pub(crate) enum Prompt {
    Chat(Vec<ChatMessage>),
    Raw(String),
}

impl Prompt {
    pub(crate) fn render(&self, template: Option<&str>) -> String {
        match self {
            Prompt::Chat(messages) => render_prompt(template, messages),
            Prompt::Raw(p) => p.clone(),
        }
    }
}

/// The frame format of one streaming API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wire {
    OpenAiChat,
    OpenAiCompletion,
    Anthropic,
    OllamaChat,
    OllamaGenerate,
}

impl Wire {
    fn content_type(self) -> &'static str {
        match self {
            Wire::OllamaChat | Wire::OllamaGenerate => "application/x-ndjson",
            _ => "text/event-stream",
        }
    }

    /// Frames before the first text.
    pub(crate) fn start(self, model: &str) -> String {
        match self {
            Wire::OpenAiChat => sse(&chunk_value("chatcmpl-bfi", now_secs(), model, json!({ "role": "assistant" }), None)),
            Wire::Anthropic => {
                let start = json!({
                    "type": "message_start",
                    "message": {
                        "id": "msg_bfi", "type": "message", "role": "assistant", "model": model,
                        "content": [], "stop_reason": null, "usage": { "input_tokens": 0, "output_tokens": 0 }
                    }
                });
                let block = json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } });
                format!("{}{}", event("message_start", &start), event("content_block_start", &block))
            }
            Wire::OpenAiCompletion | Wire::OllamaChat | Wire::OllamaGenerate => String::new(),
        }
    }

    /// One piece of generated text.
    pub(crate) fn text(self, model: &str, text: &str) -> String {
        match self {
            Wire::OpenAiChat => sse(&chunk_value("chatcmpl-bfi", now_secs(), model, json!({ "content": text }), None)),
            Wire::OpenAiCompletion => sse(&completion_chunk(model, text, None)),
            Wire::Anthropic => event(
                "content_block_delta",
                &json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": text } }),
            ),
            Wire::OllamaChat => ndjson(&json!({ "model": model, "message": { "role": "assistant", "content": text }, "done": false })),
            Wire::OllamaGenerate => ndjson(&json!({ "model": model, "response": text, "done": false })),
        }
    }

    /// Frames after the last text.
    pub(crate) fn end(self, model: &str) -> String {
        match self {
            Wire::OpenAiChat => {
                format!("{}data: [DONE]\n\n", sse(&chunk_value("chatcmpl-bfi", now_secs(), model, json!({}), Some("stop"))))
            }
            Wire::OpenAiCompletion => format!("{}data: [DONE]\n\n", sse(&completion_chunk(model, "", Some("stop")))),
            Wire::Anthropic => {
                let delta = json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" }, "usage": { "output_tokens": 0 } });
                format!(
                    "{}{}{}",
                    event("content_block_stop", &json!({ "type": "content_block_stop", "index": 0 })),
                    event("message_delta", &delta),
                    event("message_stop", &json!({ "type": "message_stop" }))
                )
            }
            Wire::OllamaChat => ndjson(&json!({ "model": model, "message": { "role": "assistant", "content": "" }, "done": true })),
            Wire::OllamaGenerate => ndjson(&json!({ "model": model, "response": "", "done": true })),
        }
    }

    /// A generation that failed after the stream started (the status is already sent).
    pub(crate) fn error(self, msg: &str) -> String {
        let err = json!({ "error": msg });
        match self {
            Wire::Anthropic => event("error", &json!({ "type": "error", "error": { "type": "api_error", "message": msg } })),
            Wire::OllamaChat | Wire::OllamaGenerate => ndjson(&err),
            Wire::OpenAiChat | Wire::OpenAiCompletion => format!("{}data: [DONE]\n\n", sse(&err)),
        }
    }
}

fn completion_chunk(model: &str, text: &str, finish: Option<&str>) -> serde_json::Value {
    json!({
        "id": "cmpl-bfi",
        "object": "text_completion",
        "model": model,
        "choices": [{ "index": 0, "text": text, "finish_reason": finish }]
    })
}

fn sse(v: &serde_json::Value) -> String {
    format!("data: {v}\n\n")
}

fn event(name: &str, v: &serde_json::Value) -> String {
    format!("event: {name}\ndata: {v}\n\n")
}

fn ndjson(v: &serde_json::Value) -> String {
    format!("{v}\n")
}

/// Generate `prompt` on the loaded engine and stream its text in `wire` frames. A request
/// that cannot start (no model, the load failed) gets its error status; a generation that
/// fails mid-stream ends with an error frame.
pub(crate) async fn respond(state: &AppState, model: &str, prompt: Prompt, params: SampleParams, wire: Wire) -> Response {
    let (started_tx, started_rx) = oneshot::channel::<Result<String, ApiError>>();
    let (tx, rx) = mpsc::unbounded_channel::<String>();
    let state = state.clone();
    let model = model.to_string();
    tokio::task::spawn_blocking(move || {
        let mut slot = state.inner.engine.lock();
        let loaded = match ensure_loaded(&mut slot, &state.inner, &model).and_then(|()| slot.as_mut().ok_or(ApiError::NoModel)) {
            Ok(l) => l,
            Err(e) => {
                let _ = started_tx.send(Err(e));
                return;
            }
        };
        let name = loaded.name.clone();
        let _ = started_tx.send(Ok(name.clone()));
        let _ = tx.send(wire.start(&name));
        let text = prompt.render(loaded.engine.chat_template());
        // A client that hung up drops the receiver; the sends then fail and are ignored.
        let done = loaded.engine.generate_text_stream(&text, params, |piece| {
            let _ = tx.send(wire.text(&name, piece));
        });
        let _ = tx.send(match done {
            Ok(_) => wire.end(&name),
            Err(e) => wire.error(&e.to_string()),
        });
    });
    match started_rx.await {
        Ok(Ok(_)) => stream_response(wire, rx),
        Ok(Err(e)) => e.into_response(),
        Err(_) => ApiError::Generate("generation task ended before it started".into()).into_response(),
    }
}

fn stream_response(wire: Wire, rx: mpsc::UnboundedReceiver<String>) -> Response {
    (
        [(header::CONTENT_TYPE, wire.content_type()), (header::CACHE_CONTROL, "no-cache")],
        Body::from_stream(Frames(rx)),
    )
        .into_response()
}

/// The frames a generation sends, as a body stream that ends when the generation does.
struct Frames(mpsc::UnboundedReceiver<String>);

impl futures_core::Stream for Frames {
    type Item = Result<String, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|f| f.map(Ok))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;

    const WIRES: [Wire; 5] = [Wire::OpenAiChat, Wire::OpenAiCompletion, Wire::Anthropic, Wire::OllamaChat, Wire::OllamaGenerate];

    /// Every frame of `body` parsed: SSE `data:` payloads, or NDJSON lines.
    fn frames(wire: Wire, body: &str) -> Vec<serde_json::Value> {
        let lines = body.lines().filter(|l| !l.is_empty());
        match wire {
            Wire::OllamaChat | Wire::OllamaGenerate => lines.map(|l| serde_json::from_str(l).unwrap()).collect(),
            _ => lines
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|d| *d != "[DONE]")
                .map(|d| serde_json::from_str(d).unwrap())
                .collect(),
        }
    }

    /// The text a client reassembles from the frames.
    fn text_of(wire: Wire, frames: &[serde_json::Value]) -> String {
        frames
            .iter()
            .filter_map(|f| match wire {
                Wire::OpenAiChat => f["choices"][0]["delta"]["content"].as_str().map(String::from),
                Wire::OpenAiCompletion => f["choices"][0]["text"].as_str().map(String::from),
                Wire::Anthropic => f["delta"]["text"].as_str().map(String::from),
                Wire::OllamaChat => f["message"]["content"].as_str().map(String::from),
                Wire::OllamaGenerate => f["response"].as_str().map(String::from),
            })
            .collect()
    }

    #[test]
    fn every_wire_frames_pieces_a_client_reassembles() {
        for wire in WIRES {
            let body = format!("{}{}{}{}", wire.start("m"), wire.text("m", "Hel"), wire.text("m", "lo \"x\""), wire.end("m"));
            let f = frames(wire, &body);
            assert_eq!(text_of(wire, &f), "Hello \"x\"", "{wire:?}");
            match wire {
                Wire::OpenAiChat | Wire::OpenAiCompletion => {
                    assert!(body.ends_with("data: [DONE]\n\n"), "{wire:?}");
                    assert_eq!(f.last().unwrap()["choices"][0]["finish_reason"], "stop");
                }
                Wire::Anthropic => {
                    for e in ["message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"] {
                        assert!(body.contains(&format!("event: {e}\n")), "{e}");
                    }
                }
                Wire::OllamaChat | Wire::OllamaGenerate => {
                    assert_eq!(f.last().unwrap()["done"], true);
                    assert!(f[..f.len() - 1].iter().all(|x| x["done"] == false));
                }
            }
        }
    }

    #[test]
    fn a_failed_generation_ends_with_an_error_frame() {
        for wire in WIRES {
            let body = wire.error("boom");
            assert!(body.contains("boom"), "{wire:?}");
            assert!(frames(wire, &body).iter().any(|f| f.to_string().contains("boom")));
        }
    }

    #[tokio::test]
    async fn regression_frames_reach_the_body_as_they_are_sent() {
        let (tx, rx) = mpsc::unbounded_channel();
        let res = stream_response(Wire::OllamaGenerate, rx);
        assert_eq!(res.headers()[header::CONTENT_TYPE], "application/x-ndjson");
        let mut body = res.into_body();
        tx.send(Wire::OllamaGenerate.text("m", "first")).unwrap();
        // The first frame is readable while the generation is still running.
        let frame = body.frame().await.expect("a frame").expect("ok").into_data().expect("data");
        assert!(String::from_utf8_lossy(&frame).contains("first"));
        drop(tx);
        assert!(body.frame().await.is_none(), "the body ends when the generation does");
    }

    #[tokio::test]
    async fn regression_a_stream_that_cannot_start_gets_its_error_status() {
        use tower::ServiceExt;
        let requests = [
            ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#),
            ("/v1/completions", r#"{"prompt":"hi","stream":true}"#),
            ("/v1/messages", r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#),
            ("/api/chat", r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#),
            ("/api/generate", r#"{"prompt":"hi","stream":true}"#),
        ];
        for (uri, body) in requests {
            let app = crate::router(AppState::new(crate::ServerConfig::default()));
            let req = axum::http::Request::post(uri).header("content-type", "application/json").body(Body::from(body)).unwrap();
            let res = app.oneshot(req).await.unwrap();
            assert_eq!(res.status(), axum::http::StatusCode::SERVICE_UNAVAILABLE, "{uri}: no model is a status, not a stream");
        }
    }

    #[test]
    fn a_raw_prompt_is_sent_as_is_and_chat_uses_the_template() {
        assert_eq!(Prompt::Raw("x <y>".into()).render(Some("ignored")), "x <y>");
        let chat = Prompt::Chat(vec![ChatMessage { role: "user".into(), content: "hi".into() }]);
        assert_eq!(chat.render(None), render_prompt(None, &[ChatMessage { role: "user".into(), content: "hi".into() }]));
    }
}
