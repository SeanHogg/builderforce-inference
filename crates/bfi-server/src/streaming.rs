//! `stream: true` as a real stream (INF-G021): text goes out as the engine generates it
//! ([`bfi_runtime::Engine::generate_text_events`]), so the HTTP time to first token is
//! the engine's, not the whole generation's.
//!
//! [`Wire`] spells each API's frames. The response starts (HTTP 200) with the first
//! piece of text, or when the generation ends, whichever comes first, so a request that
//! fails before any text (no model, an over-long prompt) still gets its error status.
//!
//! A client that hangs up, or stops reading for [`SEND_DEADLINE`], stops the generation,
//! which frees the engine. Limits: a hang-up is noticed when the engine becomes free
//! (before any load or prefill), once the prompt is processed, and then each time the
//! stable text advances; loading the model and processing the prompt themselves cannot
//! be interrupted. A request with tools enabled is answered from the finished text (a
//! tool call is only known once it has been parsed whole); its generation stops at the
//! next token once the client is gone ([`crate::handlers`]' `generate`).

pub(crate) mod wire;

use std::convert::Infallible;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use bfi_runtime::{chat_prompt, ChatMessage, ChatPrompt, ChatTemplate, PromptError, SampleParams, TextEvent};
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, oneshot};

pub(crate) use self::wire::{
    anthropic_envelope, anthropic_message_end, anthropic_message_start, chat_chunk, chat_id_created, completion_envelope,
    content_block_start, content_block_stop, ndjson, ollama_body, sse, sse_done, OllamaApi, Timings, Usage, Wire,
};
use crate::engine_port::stop_if;
use crate::handlers::{with_loaded, ApiError};
use crate::{AppState, Loaded};

/// Frames buffered between the generation and a slow client before the generation waits.
const BUFFERED_FRAMES: usize = 32;

/// How long the generation waits for a client that is not reading before it treats the
/// client as gone and frees the engine for other requests.
const SEND_DEADLINE: Duration = Duration::from_secs(30);

/// What the model is given: chat messages through its template, or a raw prompt.
pub(crate) enum Prompt {
    Chat(Vec<ChatMessage>),
    Raw(String),
}

impl Prompt {
    pub(crate) fn render<'a>(&self, template: impl Into<ChatTemplate<'a>>) -> Result<ChatPrompt, PromptError> {
        match self {
            Prompt::Chat(messages) => chat_prompt(template, messages),
            Prompt::Raw(p) => Ok(ChatPrompt { text: p.clone(), warning: None, folded: false }),
        }
    }
}

impl Loaded {
    /// The text its engine is given for `prompt`, and whether it was folded
    /// ([`ChatPrompt::folded`]).
    pub(crate) fn render(&mut self, prompt: &Prompt) -> Result<(String, bool), ApiError> {
        let ChatPrompt { text, warning, folded } = prompt.render(self.engine.chat_template()).map_err(anyhow::Error::from)?;
        self.template_warning.report(warning, |why| eprintln!("bfi serve: {}: {why}", self.name));
        Ok((text, folded))
    }
}

/// The headers of every streamed response.
pub(crate) fn stream_headers(content_type: &'static str) -> [(header::HeaderName, &'static str); 2] {
    [(header::CONTENT_TYPE, content_type), (header::CACHE_CONTROL, "no-cache")]
}

/// Generate `prompt` on the loaded engine and stream its text in `wire` frames.
pub(crate) async fn respond(state: &AppState, model: &str, prompt: Prompt, params: SampleParams, wire: Wire) -> Response {
    let state = state.clone();
    let model = model.to_string();
    respond_with(wire, move |emit| {
        let probe = emit.probe();
        with_loaded(&state, &model, move || probe.is_closed(), |loaded| {
            emit.model(&loaded.name);
            let (text, prompt_folded) = loaded.render(&prompt)?;
            // The clock is marked at every TOKEN, as on the non-streamed route: one decode
            // window, even while text is held back for an incomplete UTF-8 sequence.
            let (_, usage) = loaded.timed(|engine, clock| {
                engine.generate_text_events(&text, params, &mut || clock.mark_token(), &mut |ev| emit.event(ev))
            })?;
            Ok(Usage { prompt_folded, ..usage })
        })
    })
    .await
}

/// Run `generate` on a blocking thread and stream what it emits. It reports the model
/// name, then each piece of text; [`Emit::text`] says `Break` once the client is gone.
pub(crate) async fn respond_with<G>(wire: Wire, generate: G) -> Response
where
    G: FnOnce(&mut Emit) -> Result<Usage, ApiError> + Send + 'static,
{
    respond_within(wire, SEND_DEADLINE, generate).await
}

/// [`respond_with`], waiting at most `deadline` for the client to take each frame.
async fn respond_within<G>(wire: Wire, deadline: Duration, generate: G) -> Response
where
    G: FnOnce(&mut Emit) -> Result<Usage, ApiError> + Send + 'static,
{
    let (started, started_rx) = oneshot::channel();
    let (tx, rx) = mpsc::channel(BUFFERED_FRAMES);
    tokio::task::spawn_blocking(move || {
        let mut emit = Emit { wire, model: String::new(), prompt_tokens: 0, started: Some(started), tx, deadline, open: true };
        let result = generate(&mut emit);
        emit.finish(result);
    });
    // Until the response starts, `rx` lives in this future: a client that hangs up drops
    // it, which closes the channel the generation checks.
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
    prompt_tokens: usize,
    /// Fired once: `Ok` when the first frame is ready, `Err` for a failure before it.
    started: Option<oneshot::Sender<Result<(), ApiError>>>,
    tx: mpsc::Sender<String>,
    deadline: Duration,
    /// False once the client is gone.
    open: bool,
}

impl Emit {
    /// The model name the frames carry.
    pub(crate) fn model(&mut self, name: &str) {
        self.model = name.to_string();
    }

    /// Something that can tell, before the generation starts, whether the client is gone.
    pub(crate) fn probe(&self) -> mpsc::Sender<String> {
        self.tx.clone()
    }

    /// One report from the engine; `Break` when the client is gone.
    pub(crate) fn event(&mut self, ev: TextEvent<'_>) -> ControlFlow<()> {
        match ev {
            TextEvent::Prompt(n) => {
                self.prompt_tokens = n;
                self.open = self.open && !self.tx.is_closed();
                stop_if(!self.open)
            }
            TextEvent::Text(piece) => self.text(piece),
        }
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
                format!("{}{frame}", self.wire.start(&self.model, self.prompt_tokens))
            }
            None => frame,
        };
        self.open = self.open && deliver(&self.tx, frame, self.deadline);
        stop_if(!self.open)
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

/// Hand `frame` to the client: waits while the client is [`BUFFERED_FRAMES`] behind, at
/// most `deadline`; false at once when it is gone (the receiver was dropped, which is also
/// what a runtime shutting down does). Polls the channel rather than awaiting it, so it
/// needs no runtime (and no timer) on this blocking thread.
fn deliver(tx: &mpsc::Sender<String>, mut frame: String, deadline: Duration) -> bool {
    let until = Instant::now() + deadline;
    let mut nap = Duration::from_micros(100);
    loop {
        match tx.try_send(frame) {
            Ok(()) => return true,
            Err(TrySendError::Closed(_)) => return false,
            Err(TrySendError::Full(back)) => {
                if Instant::now() >= until {
                    return false;
                }
                frame = back;
                std::thread::sleep(nap);
                nap = (nap * 2).min(Duration::from_millis(5));
            }
        }
    }
}

fn stream_response(wire: Wire, rx: mpsc::Receiver<String>) -> Response {
    (stream_headers(wire.content_type()), Body::from_stream(Frames(rx))).into_response()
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
pub(crate) mod tests;
