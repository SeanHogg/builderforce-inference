//! The engine thread: owns the [`EngineState`] (the model never leaves it), runs one
//! command at a time, and answers each through its command's own event function — so a
//! chat's chunks and its `done` arrive on the JS thread in the order they were made.
//!
//! What must be seen while a command runs is shared state the JS thread writes
//! directly: the running chat's abort flag, and the unload request.
//!
//! A panic inside a command is the native twin of a wasm trap: the engine's state can no
//! longer be trusted, so the command — and every one after it — answers `trap`, which the
//! JS face raises as a `RuntimeError` (what a host's trap handling already keys on: it
//! starts a fresh worker, and with it a fresh engine). A lost GPU is not that: the engine
//! answers `webgpu_unavailable:`, now and for every later command.
//!
//! Every command is answered: [`Events`] dropped without an answer sends an error, so no
//! JS promise stays pending.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};

use bfi_core::panic_message;
use bfi_engine::{error, BackendChoice, EngineError, EngineState, HostProfile, Kind, LoadOptions};
use napi::threadsafe_function::{ErrorStrategy, ThreadsafeFunction, ThreadsafeFunctionCallMode};

use crate::host::{block_on, ChannelSource, ChunkSlot, NativeHost};
use crate::support;

type Sink = ThreadsafeFunction<(String, String), ErrorStrategy::Fatal>;

/// `(kind, payload)` to the JS side: `progress` / `chunk` / `skip`, then one answer: `ready` /
/// `done` / `error` / `trap`. The last clone dropped without one answers `error`.
#[derive(Clone)]
pub struct Events(Arc<Unanswered>);

struct Unanswered {
    sink: Sink,
    settled: AtomicBool,
}

impl Events {
    pub fn new(sink: Sink) -> Self {
        Self(Arc::new(Unanswered { sink, settled: AtomicBool::new(false) }))
    }

    /// It was answered another way (the call itself threw).
    pub fn settled(&self) {
        self.0.settled.store(true, Ordering::SeqCst);
    }
}

impl Drop for Unanswered {
    fn drop(&mut self) {
        if !*self.settled.get_mut() {
            send(&self.sink, "error", error(Kind::Engine, "the engine ended without answering").to_string());
        }
    }
}

fn send(sink: &Sink, kind: &str, payload: String) {
    sink.call((kind.to_string(), payload), ThreadsafeFunctionCallMode::NonBlocking);
}

pub fn emit(events: &Events, kind: &str, payload: String) {
    if !matches!(kind, "progress" | "chunk" | "skip") {
        events.settled();
    }
    send(&events.0.sink, kind, payload);
}

/// `asker` gets `done` with `work`'s payload, or `error` with its message — the work on a
/// thread of its own named `name` (a header is read from disk: neither the JS thread nor one
/// of libuv's few). A spawn failure answers the same `error` either read used.
pub fn report_on_thread(name: String, asker: Events, work: impl FnOnce() -> Result<String, String> + Send + 'static) {
    let unread = asker.clone();
    let spawned = std::thread::Builder::new().name(name).spawn(move || match work() {
        Ok(json) => emit(&asker, "done", json),
        Err(why) => emit(&asker, "error", why),
    });
    if let Err(e) = spawned {
        emit(&unread, "error", error(Kind::Engine, format!("could not start reading the model's file: {e}")).to_string());
    }
}

/// `work` (a header read from disk, on a `report_on_thread` thread) with its panic caught:
/// the answer is `work`'s, a panic the `engine_error:` either file read gives
/// (`reading {path} panicked: …`), either error as its string.
pub fn catch_read<T>(path: &str, work: impl FnOnce() -> Result<T, EngineError>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
        .unwrap_or_else(|panic| Err(error(Kind::Engine, format!("reading {path} panicked: {}", panic_message(&*panic)))))
        .map_err(|e| e.to_string())
}

pub enum Command {
    Load {
        total_bytes: f64,
        options: LoadOptions,
        /// Built when the load is dispatched, so however the command ends — run, refused
        /// by a poisoned or lost engine, or dropped unread with the thread — its `Drop`
        /// closes the slot and rejects every queued `pushChunk`.
        chunks: ChannelSource,
        events: Events,
    },
    Chat {
        request_json: String,
        cancel: Arc<AtomicBool>,
        events: Events,
    },
    /// One OpenAI `embeddings` request (the CPU backend only — see `bfi_engine::embed`).
    Embed {
        request_json: String,
        cancel: Arc<AtomicBool>,
        events: Events,
    },
    Unload,
}

impl Command {
    /// Where its answer goes (`Unload` has none).
    pub fn events(&self) -> Option<&Events> {
        match self {
            Self::Load { events, .. } | Self::Chat { events, .. } | Self::Embed { events, .. } => Some(events),
            Self::Unload => None,
        }
    }
}

/// What the JS thread and the engine thread both see.
#[derive(Default)]
pub struct Shared {
    /// A load or chat is dispatched and not yet settled — a second is `busy:`.
    pub busy: AtomicBool,
    /// `unload()` was called: the running load / chat ends `aborted`.
    pub unload: Arc<AtomicBool>,
    /// The running (or queued) chat's abort flag.
    pub cancel: Mutex<Option<Arc<AtomicBool>>>,
    /// Where `pushChunk` sends during a load.
    pub chunks: ChunkSlot,
}

pub fn spawn(choice: BackendChoice, ready: Events, shared: Arc<Shared>) -> std::io::Result<Sender<Command>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("bfi-engine".into())
        .spawn(move || run(choice, rx, ready, shared))?;
    Ok(tx)
}

/// The engine and its host's rules. A panic here (the GPU's is already the choice's own
/// failure) is an error, never a thread that ends in silence.
fn start(choice: BackendChoice) -> Result<(EngineState, HostProfile), EngineError> {
    let started = || Ok((EngineState::new(support::open(choice)?), support::profile()));
    std::panic::catch_unwind(started)
        .unwrap_or_else(|panic| Err(error(Kind::Engine, format!("the engine could not start: {}", panic_message(&*panic)))))
}

fn run(choice: BackendChoice, commands: Receiver<Command>, ready: Events, shared: Arc<Shared>) {
    let (mut state, profile) = match start(choice) {
        Ok(started) => started,
        Err(e) => return emit(&ready, "error", e.to_string()),
    };
    emit(&ready, "ready", state.backend().to_string());
    drop(ready);

    let mut poisoned: Option<String> = None;
    for command in commands {
        #[cfg(feature = "test-hooks")]
        if crate::hooks::drops_command() {
            shared.busy.store(false, Ordering::SeqCst);
            continue;
        }
        let events = command.events().cloned();
        if let Some(why) = &poisoned {
            // Drop first: a load's source must close its slot before the claim is
            // released, or it would close the NEXT load's.
            drop(command);
            shared.busy.store(false, Ordering::SeqCst);
            if let Some(events) = events {
                emit(&events, "trap", why.clone());
            }
            continue;
        }
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            execute(command, &mut state, &profile, &shared)
        }));
        if let Err(panic) = ran {
            let why = format!("the native engine panicked: {}", panic_message(&*panic));
            shared.busy.store(false, Ordering::SeqCst);
            if let Some(events) = events {
                emit(&events, "trap", why.clone());
            }
            poisoned = Some(why);
        }
    }
}

/// Run one command on the engine thread and answer it.
fn execute(command: Command, state: &mut EngineState, profile: &HostProfile, shared: &Shared) {
    match command {
        Command::Load { total_bytes, options, mut chunks, events } => {
            let result = state.begin_load().and_then(|device| {
                let mut progress = |loaded: f64, total: f64| emit(&events, "progress", format!("[{loaded},{total}]"));
                let loaded = block_on(EngineState::load(&device, profile, &mut chunks, total_bytes, &mut progress, options));
                if shared.unload.load(Ordering::SeqCst) {
                    state.unload();
                }
                state.finish_load(loaded)
            });
            // Close this load's slot before the claim is released (the next load sets its own).
            drop(chunks);
            shared.busy.store(false, Ordering::SeqCst);
            match result {
                Ok(info) => emit(&events, "done", info.to_json().to_string()),
                Err(e) => emit(&events, "error", e.to_string()),
            }
        }
        Command::Chat { request_json, cancel, events } => {
            let result = state.begin_chat().and_then(|mut loaded| {
                let mut chunk = |c: &str| {
                    emit(&events, "chunk", c.to_string());
                    Ok(())
                };
                let stop = loaded.stop_on([cancel, Arc::clone(&shared.unload)]);
                let answer = block_on(EngineState::chat(&mut loaded, &request_json, &NativeHost, &mut chunk, &*stop));
                if shared.unload.load(Ordering::SeqCst) {
                    state.unload();
                }
                state.finish_chat(loaded, answer)
            });
            shared.busy.store(false, Ordering::SeqCst);
            match result {
                Ok(completion) => emit(&events, "done", completion),
                Err(e) => emit(&events, "error", e.to_string()),
            }
        }
        Command::Embed { request_json, cancel, events } => {
            let result = state.begin_chat().and_then(|mut loaded| {
                let stop = loaded.stop_on([cancel, Arc::clone(&shared.unload)]);
                let answer = block_on(EngineState::embed(&mut loaded, &request_json, &NativeHost, &*stop));
                if shared.unload.load(Ordering::SeqCst) {
                    state.unload();
                }
                state.finish_chat(loaded, answer)
            });
            shared.busy.store(false, Ordering::SeqCst);
            match result {
                Ok(response) => emit(&events, "done", response),
                Err(e) => emit(&events, "error", e.to_string()),
            }
        }
        Command::Unload => {
            shared.unload.store(false, Ordering::SeqCst);
            state.unload();
        }
    }
}
