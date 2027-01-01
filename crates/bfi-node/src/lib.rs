//! `bfi-node`: bfi's own engine inside a Node process — the editor's extension host —
//! as a native addon. The engine is `bfi-engine` (the same state machine, load, chat and
//! `contextFor` `bfi-web` runs in a browser); this crate is its napi face:
//!
//! - [`thread`]: one engine thread per engine — it owns the model and runs one command
//!   at a time, so the JS thread never decodes.
//! - [`support`]: the native capability probe (a wgpu adapter, the machine's RAM) and
//!   the device opener: native wgpu on Vulkan (Metal on macOS), else the multi-threaded
//!   CPU backend (its pool sized by `bfi_core::init_global_pool`).
//! - [`probe`]: one such probe at a time, off libuv's few threads, for every worker.
//! - [`expert_sizes`](mod@expert_sizes): what a model file's experts take, before a load.
//! - [`fit`]: the load's own memory plan of a model file, before a host downloads it.
//! - [`host`]: the engine thread's clock, executor and the pushed-chunk byte source.
//!
//! The JS face is `index.js` — the `BfiEngine` class with `bfi-web`'s contract
//! (`create` / `support` / `contextFor` / `load(ReadableStream, …)` / `chat` / `unload`) and
//! `expertSizes` and `fit`, which read files and so are not in `bfi-web`, built over this
//! low-level surface: every command answers through its own `(kind, payload)` event function,
//! and `load` pulls the stream through `pushChunk`.

mod expert_sizes;
mod fit;
#[cfg(feature = "test-hooks")]
mod hooks;
mod host;
mod probe;
mod support;
mod thread;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

use bfi_engine::{context_for as plan_context, BackendChoice, LoadOptions};
use napi::bindgen_prelude::Buffer;
use napi::threadsafe_function::ThreadSafeCallContext;
use napi::{Env, JsFunction, JsObject};
use napi_derive::napi;

use crate::host::{Ack, ChannelSource, Chunk};
use crate::thread::{Command, Events, Shared};

fn reason(msg: impl Into<String>) -> napi::Error {
    napi::Error::from_reason(msg.into())
}

/// A JS `(kind, payload) => void` as the engine thread's event sink.
fn events(f: &JsFunction) -> napi::Result<Events> {
    let sink = f.create_threadsafe_function(0, |ctx: ThreadSafeCallContext<(String, String)>| {
        let (kind, payload) = ctx.value;
        Ok(vec![ctx.env.create_string(&kind)?, ctx.env.create_string(&payload)?])
    })?;
    Ok(Events::new(sink))
}

/// What this addon exports, numbered: `index.js` refuses an addon with another number, so the
/// two are never mixed. 1 is every addon without it.
#[napi]
pub const INTERFACE: u32 = 5;

/// The capability record. `onEvent` gets `done` with its JSON (`BfiSupport`), or `error`.
#[napi(js_name = "support")]
pub fn support_json(on_event: Option<JsFunction>) -> napi::Result<()> {
    // An index.js of interface 1 passes none, and does not check the number.
    let on_event = on_event.ok_or_else(|| {
        reason("engine_error: index.js and the addon are from different builds of @seanhogg/bfi-node. Install both from the same build.")
    })?;
    probe::ask(events(&on_event)?);
    Ok(())
}

/// The options of a load, as `index.js` sends them.
fn load_options(json: &str) -> LoadOptions {
    LoadOptions::from_json(serde_json::from_str(json).ok().as_ref())
}

/// What the experts of the model file at `path` take, from its header, in a load with these
/// options (`null` = none). `onEvent` gets `done` with the JSON (`BfiExpertSizes`, or `null` for a
/// model without experts), or `error`.
#[napi(js_name = "expertSizes")]
pub fn expert_sizes_json(path: String, options_json: Option<String>, on_event: JsFunction) -> napi::Result<()> {
    let options = options_json.as_deref().map(load_options).unwrap_or_default();
    expert_sizes::ask(path, options, events(&on_event)?);
    Ok(())
}

/// The load's own memory plan of the model file at `path` (`BfiFitReport`), from its header, in
/// a CPU load with these options (`null` = none). `onEvent` gets `done` with the JSON, or
/// `error`.
#[napi(js_name = "fit")]
pub fn fit_json(path: String, options_json: Option<String>, on_event: JsFunction) -> napi::Result<()> {
    let options = options_json.as_deref().map(load_options).unwrap_or_default();
    fit::ask(path, options, events(&on_event)?);
    Ok(())
}

/// `contextFor` over a `BfiContextShape` JSON, under this machine's CPU rules.
#[napi(js_name = "contextFor")]
pub fn context_for(shape_json: String) -> f64 {
    serde_json::from_str(&shape_json).map_or(0, |shape| plan_context(&shape, &support::profile())) as f64
}

/// Start an engine on `backend` (`webgpu` / `cpu` / `auto`, default `auto`). `onEvent`
/// gets `ready` with the backend name once the device is open, or `error`.
#[napi(js_name = "createEngine")]
pub fn create_engine(backend: Option<String>, on_event: JsFunction) -> napi::Result<NativeEngine> {
    let choice = BackendChoice::parse(backend.as_deref()).map_err(|e| reason(e.to_string()))?;
    // Size the CPU backend's pool before any kernel runs (no-op after the first call).
    bfi_core::init_global_pool();
    let shared = Arc::new(Shared::default());
    let commands = thread::spawn(choice, events(&on_event)?, shared.clone())
        .map_err(|e| reason(format!("engine_error: could not start the engine thread: {e}")))?;
    Ok(NativeEngine {
        commands: Mutex::new(Some(commands)),
        shared,
    })
}

#[napi]
pub struct NativeEngine {
    commands: Mutex<Option<Sender<Command>>>,
    shared: Arc<Shared>,
}

impl NativeEngine {
    /// Claim the engine for a load / chat: `busy:` while one is dispatched.
    fn claim(&self) -> napi::Result<()> {
        if self.shared.busy.swap(true, Ordering::SeqCst) {
            return Err(reason("busy: another load or chat is running"));
        }
        Ok(())
    }

    /// Hand a command to the engine thread; it comes back once the thread is gone.
    fn dispatch(&self, command: Command) -> Option<Command> {
        match self.commands.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
            Some(tx) => tx.send(command).err().map(|e| e.0),
            None => Some(command),
        }
    }

    /// Dispatch a claimed load / chat, releasing the claim when nothing will run it.
    fn run_claimed(&self, command: Command) -> napi::Result<()> {
        let Some(refused) = self.dispatch(command) else { return Ok(()) };
        // The error returned here is the answer.
        if let Some(events) = refused.events() {
            events.settled();
        }
        self.shared.busy.store(false, Ordering::SeqCst);
        Err(reason("engine_error: the engine was disposed (or its device failed to open)"))
    }

    /// The event sink for a claimed command, releasing the claim when it cannot be made.
    fn claimed_events(&self, on_event: &JsFunction) -> napi::Result<Events> {
        events(on_event).inspect_err(|_| self.shared.busy.store(false, Ordering::SeqCst))
    }

    /// Claim the engine and dispatch the abortable command `command(cancel, events)`,
    /// its cancel flag registered for [`NativeEngine::abort`] (a chat, an embed).
    fn run_abortable(
        &self,
        on_event: &JsFunction,
        command: impl FnOnce(Arc<AtomicBool>, Events) -> Command,
    ) -> napi::Result<()> {
        self.claim()?;
        let events = self.claimed_events(on_event)?;
        let cancel = Arc::new(AtomicBool::new(false));
        *self.shared.cancel.lock().unwrap_or_else(|p| p.into_inner()) = Some(cancel.clone());
        self.run_claimed(command(cancel, events))
    }

    /// What `dispose` does — and what the finalizer does when the JS side goes away
    /// without one (a worker torn down mid-turn): end the running command and let the
    /// thread exit, so neither it nor the model outlives the engine.
    fn stop(&self) {
        self.shared.unload.store(true, Ordering::SeqCst);
        self.abort();
        // A load blocked on the next chunk: no sender left, so its read fails now.
        self.shared.chunks.lock().unwrap_or_else(|p| p.into_inner()).take();
        self.commands.lock().unwrap_or_else(|p| p.into_inner()).take();
    }

    fn push(&self, chunk: Chunk) -> Result<(), Chunk> {
        match self.shared.chunks.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
            Some(tx) => tx.send(chunk).map_err(|e| e.0),
            None => Err(chunk),
        }
    }
}

#[napi]
impl NativeEngine {
    /// Begin a load of a `totalBytes` GGUF; the bytes follow through `pushChunk`, then
    /// `endChunks` (or `failChunks`). `onEvent`: `progress` (`[loaded,total]`) and `skip` (the
    /// number of a stream, from 0 in the order they are pushed: nothing more of it is needed, so
    /// cancel it and call `endChunks`), then `done` (`BfiModelInfo` JSON) or `error`.
    #[napi]
    pub fn load(&self, total_bytes: f64, options_json: String, on_event: JsFunction) -> napi::Result<()> {
        self.claim()?;
        let events = self.claimed_events(&on_event)?;
        let options = load_options(&options_json);
        let (tx, rx) = std::sync::mpsc::channel();
        *self.shared.chunks.lock().unwrap_or_else(|p| p.into_inner()) = Some(tx);
        let chunks = ChannelSource::new(rx, self.shared.chunks.clone(), events.clone());
        self.run_claimed(Command::Load { total_bytes, options, chunks, events })
    }

    /// One chunk of the GGUF; the promise settles when the engine takes it.
    #[napi(js_name = "pushChunk", ts_return_type = "Promise<void>")]
    pub fn push_chunk(&self, env: Env, chunk: Buffer) -> napi::Result<JsObject> {
        let (ack, promise): (Ack, JsObject) = env.create_deferred()?;
        if let Err(Chunk::Data(_, ack)) = self.push(Chunk::Data(chunk.to_vec(), ack)) {
            ack.reject(reason("load_failed: no load is reading chunks"));
        }
        Ok(promise)
    }

    /// The stream ended.
    #[napi(js_name = "endChunks")]
    pub fn end_chunks(&self) {
        let _ = self.push(Chunk::End);
    }

    /// The stream failed; the load ends `load_failed: stream errored: <message>`.
    #[napi(js_name = "failChunks")]
    pub fn fail_chunks(&self, message: String) {
        let _ = self.push(Chunk::Fail(message));
    }

    /// One OpenAI `chat.completions` request. `onEvent`: `chunk` (chunk JSON) for each
    /// streamed chunk, then `done` (the completion JSON) or `error`.
    #[napi]
    pub fn chat(&self, request_json: String, on_event: JsFunction) -> napi::Result<()> {
        self.run_abortable(&on_event, |cancel, events| Command::Chat { request_json, cancel, events })
    }

    /// One OpenAI `embeddings` request (`{ input }`) on the loaded model — an engine created
    /// with `backend: 'cpu'`. `onEvent`: `done` (the embeddings JSON) or `error`. Claims the
    /// engine like a chat (`busy:` while another command runs), and `abort` ends it.
    #[napi]
    pub fn embed(&self, request_json: String, on_event: JsFunction) -> napi::Result<()> {
        self.run_abortable(&on_event, |cancel, events| Command::Embed { request_json, cancel, events })
    }

    /// End the running chat (`aborted`): at its next step, or inside a step that reads experts from
    /// disk.
    #[napi]
    pub fn abort(&self) {
        if let Some(cancel) = self.shared.cancel.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
            cancel.store(true, Ordering::SeqCst);
        }
    }

    /// Drop the model; a running load / chat ends `aborted`.
    #[napi]
    pub fn unload(&self) {
        self.shared.unload.store(true, Ordering::SeqCst);
        if self.dispatch(Command::Unload).is_some() {
            self.shared.unload.store(false, Ordering::SeqCst);
        }
    }

    /// Stop the engine thread: a running chat ends as by [`Self::abort`], a running load at its
    /// next chunk (the stream is closed under it), and the model is freed.
    #[napi]
    pub fn dispose(&self) {
        self.stop();
    }
}

impl Drop for NativeEngine {
    fn drop(&mut self) {
        self.stop();
    }
}
