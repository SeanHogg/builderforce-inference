//! `stream: true` as a real stream (INF-G021): text goes out as the engine generates it
//! ([`bfi_runtime::Engine::generate_text_stream`]), so the HTTP time to first token is
//! the engine's, not the whole generation's.
//!
//! [`Wire`] spells each API's frames. The response starts (HTTP 200) with the first
//! piece of text, or when the generation ends, whichever comes first, so a request that
//! fails before any text (no model, an over-long prompt) still gets its error status. A
//! client that hangs up stops the generation at its next token, which frees the engine.
//! A request with tools enabled is still answered from the finished text: a tool call is
//! only known once it has been parsed whole.

mod wire;

use std::convert::Infallible;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::task::{Context, Poll};

use axum::body::Body;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use bfi_runtime::{render_prompt, ChatMessage, SampleParams};
use tokio::sync::{mpsc, oneshot};

pub(crate) use self::wire::{Usage, Wire};
use crate::handlers::{ensure_loaded, ApiError};
use crate::AppState;

/// Frames buffered between the generation and a slow client before the generation waits.
const BUFFERED_FRAMES: usize = 32;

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

/// Generate `prompt` on the loaded engine and stream its text in `wire` frames.
pub(crate) async fn respond(state: &AppState, model: &str, prompt: Prompt, params: SampleParams, wire: Wire) -> Response {
    let state = state.clone();
    let model = model.to_string();
    respond_with(wire, move |emit| {
        let mut slot = state.inner.engine.lock();
        ensure_loaded(&mut slot, &state.inner, &model)?;
        let loaded = slot.as_mut().ok_or(ApiError::NoModel)?;
        emit.model(&loaded.name);
        let text = prompt.render(loaded.engine.chat_template());
        loaded
            .engine
            .generate_text_stream(&text, params, |piece| emit.text(piece))
            .map_err(|e| ApiError::Generate(e.to_string()))?;
        Ok(Usage { prompt_tokens: loaded.engine.last_prompt_tokens(), completion_tokens: loaded.engine.last_generated_tokens() })
    })
    .await
}

/// Run `generate` on a blocking thread and stream what it emits. It reports the model
/// name, then each piece of text; [`Emit::text`] says `Break` once the client is gone.
pub(crate) async fn respond_with<G>(wire: Wire, generate: G) -> Response
where
    G: FnOnce(&mut Emit) -> Result<Usage, ApiError> + Send + 'static,
{
    let (started, started_rx) = oneshot::channel();
    let (tx, rx) = mpsc::channel(BUFFERED_FRAMES);
    tokio::task::spawn_blocking(move || {
        let mut emit = Emit { wire, model: String::new(), started: Some(started), tx, open: true };
        let result = generate(&mut emit);
        emit.finish(result);
    });
    match started_rx.await {
        Ok(Ok(())) => stream_response(wire, rx),
        Ok(Err(e)) => e.into_response(),
        Err(_) => ApiError::Generate("generation task ended before it started".into()).into_response(),
    }
}

/// Where a generation sends its text: frames to the client, the start of the response
/// with the first of them.
pub(crate) struct Emit {
    wire: Wire,
    model: String,
    /// Fired once: `Ok` when the first frame is ready, `Err` for a failure before it.
    started: Option<oneshot::Sender<Result<(), ApiError>>>,
    tx: mpsc::Sender<String>,
    /// False once the client is gone.
    open: bool,
}

impl Emit {
    /// The model name the frames carry.
    pub(crate) fn model(&mut self, name: &str) {
        self.model = name.to_string();
    }

    /// Send one piece of text; `Break` when the client has hung up.
    pub(crate) fn text(&mut self, piece: &str) -> ControlFlow<()> {
        let frame = self.wire.text(&self.model, piece);
        self.send(frame)
    }

    fn send(&mut self, frame: String) -> ControlFlow<()> {
        let frame = match self.started.take() {
            Some(started) => {
                let _ = started.send(Ok(()));
                format!("{}{frame}", self.wire.start(&self.model))
            }
            None => frame,
        };
        // Waits while the client is BUFFERED_FRAMES behind; fails once it is gone.
        self.open = self.open && self.tx.blocking_send(frame).is_ok();
        if self.open {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    }

    fn finish(mut self, result: Result<Usage, ApiError>) {
        match result {
            Ok(usage) => {
                let end = self.wire.end(&self.model, usage);
                let _ = self.send(end);
            }
            Err(e) => match self.started.take() {
                Some(started) => {
                    let _ = started.send(Err(e));
                }
                None => {
                    let frame = self.wire.error(&e.message());
                    let _ = self.send(frame);
                }
            },
        }
    }
}

fn stream_response(wire: Wire, rx: mpsc::Receiver<String>) -> Response {
    (
        [(header::CONTENT_TYPE, wire.content_type()), (header::CACHE_CONTROL, "no-cache")],
        Body::from_stream(Frames(rx)),
    )
        .into_response()
}

/// The frames a generation sends, as a body stream that ends when the generation does.
struct Frames(mpsc::Receiver<String>);

impl futures_core::Stream for Frames {
    type Item = Result<String, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|f| f.map(Ok))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};

    use axum::http::StatusCode;
    use http_body_util::BodyExt;

    use super::wire::tests::{frames, text_of, WIRES};
    use super::*;

    async fn next_frame(body: &mut Body) -> Option<String> {
        let frame = body.frame().await?.expect("ok").into_data().expect("data");
        Some(String::from_utf8(frame.to_vec()).unwrap())
    }

    #[tokio::test]
    async fn the_first_frame_is_readable_while_the_generation_runs() {
        let gate = Arc::new(Barrier::new(2));
        let g = Arc::clone(&gate);
        let res = respond_with(Wire::OllamaGenerate, move |emit| {
            emit.model("m");
            let _ = emit.text("first");
            g.wait(); // the generation is still running until the test has read the frame
            let _ = emit.text(" second");
            Ok(Usage { prompt_tokens: 3, completion_tokens: 2 })
        })
        .await;
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers()[header::CONTENT_TYPE], "application/x-ndjson");
        let mut body = res.into_body();
        let first = next_frame(&mut body).await.expect("a frame");
        assert!(first.contains("first"), "{first}");
        gate.wait();
        let mut rest = String::new();
        while let Some(f) = next_frame(&mut body).await {
            rest.push_str(&f);
        }
        let all = format!("{first}{rest}");
        assert_eq!(text_of(Wire::OllamaGenerate, &frames(Wire::OllamaGenerate, &all)), "first second");
        assert!(rest.contains("\"eval_count\":2"), "{rest}");
    }

    #[tokio::test]
    async fn a_client_that_hangs_up_stops_the_generation() {
        let generated = Arc::new(AtomicUsize::new(0));
        let n = Arc::clone(&generated);
        let res = respond_with(Wire::OpenAiChat, move |emit| {
            emit.model("m");
            for _ in 0..10_000 {
                n.fetch_add(1, Ordering::SeqCst);
                if emit.text("tok").is_break() {
                    break;
                }
            }
            Ok(Usage::default())
        })
        .await;
        let mut body = res.into_body();
        assert!(next_frame(&mut body).await.is_some());
        drop(body); // the client hangs up
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        let made = generated.load(Ordering::SeqCst);
        assert!(made < 10_000, "the generation must stop once nobody reads it: {made} pieces");
        assert!(made <= BUFFERED_FRAMES + 3, "at most a channel's worth past the hang-up: {made}");
    }

    #[tokio::test]
    async fn a_failure_before_any_text_is_an_error_status_not_a_stream() {
        for wire in WIRES {
            let res = respond_with(wire, |emit| {
                emit.model("m");
                Err(ApiError::Generate("context_exceeded: prompt too long".into()))
            })
            .await;
            assert_eq!(res.status(), StatusCode::INTERNAL_SERVER_ERROR, "{wire:?}");
            assert_ne!(res.headers()[header::CONTENT_TYPE], "text/event-stream");
        }
    }

    #[tokio::test]
    async fn a_failure_after_text_ends_the_stream_with_an_error_frame() {
        let res = respond_with(Wire::OpenAiChat, |emit| {
            emit.model("m");
            let _ = emit.text("partial");
            Err(ApiError::Generate("boom".into()))
        })
        .await;
        assert_eq!(res.status(), StatusCode::OK);
        let body = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        let f = frames(Wire::OpenAiChat, &body);
        assert_eq!(text_of(Wire::OpenAiChat, &f), "partial");
        assert_eq!(f.last().unwrap()["error"]["type"], "server_error");
    }

    #[tokio::test]
    async fn an_empty_generation_still_streams_its_start_and_end() {
        let res = respond_with(Wire::Anthropic, |emit| {
            emit.model("m");
            Ok(Usage { prompt_tokens: 4, completion_tokens: 0 })
        })
        .await;
        assert_eq!(res.status(), StatusCode::OK);
        let body = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert!(body.starts_with("event: message_start\n"), "{body}");
        assert!(body.contains("event: message_stop\n"));
    }

    #[tokio::test]
    async fn a_stream_that_cannot_start_gets_its_error_status() {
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
            assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri}: no model is a status, not a stream");
        }
    }

    #[test]
    fn a_raw_prompt_is_sent_as_is_and_chat_uses_the_template() {
        assert_eq!(Prompt::Raw("x <y>".into()).render(Some("ignored")), "x <y>");
        let msgs = vec![ChatMessage { role: "user".into(), content: "hi".into() }];
        assert_eq!(Prompt::Chat(msgs.clone()).render(None), render_prompt(None, &msgs));
    }
}
