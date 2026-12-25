//! A real device loss under the engine: hosts drop a dead GPU engine on the exact prefix
//! `webgpu_unavailable:`. One test, in a process of its own, because the process has one
//! device and it dies here.

mod toy;

use bfi_core::resident::{block_on, native_limits, open_native, Gpu};
use bfi_engine::{AdapterInfo, ByteSource, Device, EngineError, EngineState, Host, HostProfile, LoadOptions, Loaded};

struct Clock;
impl Host for Clock {
    fn now_secs(&self) -> u64 {
        1
    }
    async fn yield_now(&self) {}
}

/// The toy in 64 KiB chunks; the device dies before the third.
struct Chunks {
    left: std::vec::IntoIter<Vec<u8>>,
    given: usize,
    dies: Option<Gpu>,
}

impl ByteSource for Chunks {
    async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        self.given += 1;
        if let (3, Some(gpu)) = (self.given, &self.dies) {
            gpu.destroy_device();
        }
        Ok(self.left.next())
    }
}

fn load(device: &Device, file: &[u8], dies: Option<Gpu>) -> Result<Loaded, EngineError> {
    let chunks: Vec<_> = file.chunks(1 << 16).map(<[u8]>::to_vec).collect();
    assert!(chunks.len() > 4, "tensors must still be on their way at the third chunk");
    let mut source = Chunks { left: chunks.into_iter(), given: 0, dies };
    let options = LoadOptions::from_json(None);
    block_on(EngineState::load(device, &HostProfile::WASM, &mut source, file.len() as f64, &mut |_, _| {}, options))
}

fn chat(engine: &mut EngineState) -> Result<String, EngineError> {
    let mut loaded = engine.begin_chat()?;
    let request = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0}"#;
    let answer = block_on(EngineState::chat(&mut loaded, request, &Clock, &mut |_| Ok(()), &|| false));
    engine.finish_chat(loaded, answer)
}

fn assert_unavailable<T>(ended: Result<T, EngineError>, case: &str) {
    let error = ended.err().unwrap_or_else(|| panic!("{case} worked on a lost device")).to_string();
    assert!(error.starts_with("webgpu_unavailable: "), "{case}: {error}");
}

#[test]
fn regression_a_lost_device_is_webgpu_unavailable_from_every_call() {
    let file = toy::gguf();
    // Also what crates/bfi-node/test loads.
    std::fs::write(std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("toy.gguf"), &file).unwrap();
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the lost device test") else { return };
    let limits = native_limits().unwrap();
    let adapter = AdapterInfo {
        supported: true,
        reason: None,
        max_buffer_bytes: limits.max_buffer_bytes as f64,
        max_binding_bytes: limits.max_binding_bytes as f64,
        f16: limits.f16,
    };
    let device = Device::Gpu { gpu: gpu.clone(), adapter };

    let mut idle = EngineState::new(device.clone());
    let target = idle.begin_load().unwrap();
    let loaded = load(&target, &file, None);
    assert_eq!(idle.finish_load(loaded).unwrap().to_json()["backend"], "webgpu");
    chat(&mut idle).expect("a turn on the healthy device");

    let mut loading = EngineState::new(device);
    let target = loading.begin_load().unwrap();
    let ended = load(&target, &file, Some(gpu));
    assert_unavailable(loading.finish_load(ended), "the load it was lost under");
    for again in ["the first call after", "a later call"] {
        assert_unavailable(loading.begin_load(), again);
        assert_unavailable(chat(&mut idle), again);
        assert_unavailable(idle.begin_load(), again);
    }
}
