//! An `auto` or `webgpu` engine on this machine's GPU, loading toy files from memory.

use std::collections::VecDeque;

use bfi_core::resident::{block_on, native_limits, open_native, Gpu};
use bfi_engine::{
    AdapterInfo, BackendChoice, ByteSource, Device, EngineError, EngineState, Host, HostProfile, LoadOptions, Loaded, ModelInfo,
};
use serde_json::{json, Value};

/// The process's GPU and what it offers (`None` skips the test).
pub fn gpu() -> Option<(Gpu, AdapterInfo)> {
    let gpu = bfi_core::gpu_or_skip(open_native(), "the auto engine tests")?;
    let limits = native_limits().unwrap();
    let (max_buffer_bytes, max_binding_bytes) = (limits.max_buffer_bytes as f64, limits.max_binding_bytes as f64);
    Some((gpu, AdapterInfo { supported: true, reason: None, max_buffer_bytes, max_binding_bytes, f16: limits.f16 }))
}

pub fn engine(choice: BackendChoice, (gpu, adapter): (Gpu, AdapterInfo)) -> EngineState {
    EngineState::new(choice.open(|| Ok(Device::Gpu { gpu, adapter })).unwrap())
}

/// Files one after another in 4 KiB chunks, each ending once; counts the bytes read.
struct Files {
    left: VecDeque<VecDeque<Vec<u8>>>,
    read: usize,
}

impl ByteSource for Files {
    async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let chunk = self.left.front_mut().and_then(VecDeque::pop_front);
        if chunk.is_none() {
            self.left.pop_front();
        }
        self.read += chunk.as_ref().map_or(0, Vec::len);
        Ok(chunk)
    }
}

/// Load `files` (an adapter, the model, a draft: those that `options` names) and say how
/// many bytes that read.
pub fn load(engine: &mut EngineState, profile: &HostProfile, files: &[&[u8]], options: Value) -> (Result<ModelInfo, EngineError>, usize) {
    let (ended, read) = load_unsettled(engine, profile, files, options);
    (engine.finish_load(ended), read)
}

/// [`load`] up to where the engine has yet to hear how it ended.
pub fn load_unsettled(engine: &mut EngineState, profile: &HostProfile, files: &[&[u8]], options: Value) -> (Result<Loaded, EngineError>, usize) {
    let device = engine.begin_load().unwrap();
    let left = files.iter().map(|f| f.chunks(4096).map(<[u8]>::to_vec).collect()).collect();
    let mut source = Files { left, read: 0 };
    let options = LoadOptions::from_json(Some(&options));
    let ended = block_on(EngineState::load(&device, profile, &mut source, 1.0, &mut |_, _| {}, options));
    (ended, source.read)
}

struct Now;
impl Host for Now {
    fn now_secs(&self) -> u64 {
        1
    }
    async fn yield_now(&self) {}
}

/// A four-token turn.
pub fn chat(engine: &mut EngineState) -> Result<Value, EngineError> {
    ask(engine, &saying("hi"), &mut |_| Ok(()), false)
}

/// A request for four tokens in answer to `content`.
pub fn saying(content: &str) -> Value {
    json!({ "messages": [{ "role": "user", "content": content }], "max_tokens": 4, "temperature": 0 })
}

/// The answer to `request`, each chunk of a streamed one given to `on_chunk`.
pub fn ask(
    engine: &mut EngineState,
    request: &Value,
    on_chunk: &mut dyn FnMut(&str) -> Result<(), EngineError>,
    stop: bool,
) -> Result<Value, EngineError> {
    let mut loaded = engine.begin_chat()?;
    let answer = block_on(EngineState::chat(&mut loaded, &request.to_string(), &Now, on_chunk, &|| stop));
    engine.finish_chat(loaded, answer).map(|text| serde_json::from_str(&text).unwrap())
}
