//! HTTP handlers, one module per API family. Generate paths return 503 when no engine
//! is loaded.

mod anthropic;
mod device;
mod engine;
mod manage;
mod models;
mod ollama;
mod openai;
mod requests;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bfi_runtime::{apply_tools, parse_tool_calls, prepend_tools_block, ChatMessage, OfferedTools, ParsedToolCall, SampleParams};
use serde_json::{json, Value};

use self::engine::{generate, Generated};
use crate::streaming::{self, Prompt, Usage, Wire};
use crate::AppState;

pub use self::anthropic::v1_messages;
pub(crate) use self::engine::{now_secs, with_loaded, ApiError, Source};
#[cfg(test)]
pub(crate) use self::engine::{installed_in, LoadGuard};
pub use self::manage::{api_delete, api_pull};
pub use self::models::{api_ps, api_show, api_tags, v1_models};
pub use self::ollama::{api_chat, api_generate};
pub use self::openai::{v1_chat_completions, v1_completions, v1_embeddings};

/// What a handler answers: its response, or the error (in JSON, with its status).
type Answer = Result<Response, ApiError>;

/// Never waits on a generation: the loaded model is published beside the engine. It needs no
/// API key, so what describes the machine (the GPU's name, why it is used) is `/api/ps`'s only.
pub async fn health(State(state): State<AppState>) -> Json<Value> {
    let published = state.inner.published.read();
    let device = published.as_ref().map(|m| &m.device.device);
    Json(json!({ "status": "ok", "engine": "bfi", "device": device }))
}

pub async fn api_version() -> Json<Value> {
    Json(json!({ "version": env!("CARGO_PKG_VERSION") }))
}

/// A generation's answer: streamed live in `wire` frames when `live`, else generated
/// whole and written by `finished`.
async fn answer(
    state: &AppState,
    model: &str,
    prompt: Prompt,
    params: SampleParams,
    live: bool,
    wire: Wire,
    finished: impl FnOnce(Generated) -> Response,
) -> Answer {
    if live {
        return Ok(streaming::respond(state, model, prompt, params, wire).await);
    }
    Ok(finished(generate(state, model, prompt, params).await?))
}

/// A chat request as the chat APIs share it.
struct Chat<'a> {
    model: &'a str,
    messages: Vec<ChatMessage>,
    params: SampleParams,
    stream: bool,
    tools: Option<&'a Value>,
    tool_choice: Option<&'a Value>,
}

/// How a chat API writes a finished answer (`model`, `text`, the tools it may call, `usage`):
/// as its stream all at once (tool calls are only known at the end), or as its JSON body.
struct ChatWriters {
    wire: Wire,
    streamed: fn(&str, &str, Option<&OfferedTools>, Usage) -> Response,
    whole: fn(&str, &str, Option<&OfferedTools>, Usage) -> Value,
}

/// Answer a chat request: with its tools offered to the model (constraining the sampler
/// and described ahead of the messages), streamed live when it asks for a stream and no
/// tools are on, else generated whole and written by `w`.
async fn chat_answer(state: &AppState, chat: Chat<'_>, w: ChatWriters) -> Answer {
    let Chat { model, mut messages, mut params, stream, tools, tool_choice } = chat;
    let (tools, tools_on) = apply_tools(&mut params, tools, tool_choice).map_err(ApiError::BadRequest)?;
    prepend_tools_block(&mut messages, &tools, &params.tool_choice);
    let offered = tools_on.then(|| OfferedTools::new(&tools));
    answer(state, model, Prompt::Chat(messages), params, stream && !tools_on, w.wire, |g| {
        if stream {
            (w.streamed)(&g.name, &g.text, offered.as_ref(), g.usage)
        } else {
            Json((w.whole)(&g.name, &g.text, offered.as_ref(), g.usage)).into_response()
        }
    })
    .await
}

/// The calls `text` makes of `tools` (`None`: tools are off), when it is one.
fn tool_calls(text: &str, tools: Option<&OfferedTools>) -> Option<Vec<ParsedToolCall>> {
    parse_tool_calls(text, tools?)
}

/// Every non-streamed error body: `{"error": msg}` with its status.
pub(crate) fn json_error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}
