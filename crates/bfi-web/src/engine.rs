//! The exported `BfiEngine` class — `bfi_engine::EngineState` behind wasm-bindgen
//! promises. Owns its backend (a WebGPU device, or the CPU) and at most one loaded
//! model; `load` / `chat` are exclusive (a second call while one runs rejects with
//! `busy:`), `unload` during a chat aborts it. Once a WebGPU device is lost
//! (`device.lost`), the model is dropped and every later `load` / `chat` rejects with
//! `webgpu_unavailable:` — create a new engine.

use std::cell::RefCell;
use std::rc::Rc;

#[cfg(feature = "webgpu")]
use bfi_core::resident::open_webgpu;
use bfi_engine::{context_for, error, BackendChoice, Device, EngineState, HostProfile, Kind, LoadOptions};
use js_sys::{Function, Object, Promise};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

use crate::js::{self, js_error, StreamSource, WebHost};
use crate::recheck::{opened, Rechecked};
use crate::support;

/// Open the backend `choice` names. The browser cannot block, so the GPU is opened by
/// awaiting CubeCL's setup — and only after `requestAdapter()` confirmed an adapter
/// (asking for the device alone could not say whether there is a GPU at all).
async fn open(choice: BackendChoice) -> Result<Device, JsValue> {
    if choice == BackendChoice::Cpu {
        return Ok(Device::Cpu);
    }
    match opened(find_gpu(choice)).await {
        Ok(found) => found?(),
        Err(why) => choice.open(|| Err(why)).map_err(js_error),
    }
}

/// Makes the device of what was found. Dropped uncalled when that came too late, which gives
/// a GPU device back.
type Found = Box<dyn FnOnce() -> Result<Device, JsValue>>;

async fn find_gpu(choice: BackendChoice) -> Result<Found, JsValue> {
    let adapter = match support::webgpu_adapter().await {
        Ok(adapter) => adapter,
        Err(why) => return Ok(Box::new(move || choice.without_gpu(why).map_err(js_error))),
    };
    #[cfg(feature = "webgpu")]
    {
        let found = open_webgpu().await;
        Ok(Box::new(move || choice.open(|| found.map(|gpu| Device::Gpu { gpu: gpu.take(), adapter })).map_err(js_error)))
    }
    #[cfg(not(feature = "webgpu"))]
    unreachable!("a build without WebGPU found {adapter:?}")
}

/// bfi in the browser, on WebGPU or the CPU. See `README.md` for the JS contract.
#[wasm_bindgen]
pub struct BfiEngine {
    state: Rc<RefCell<EngineState>>,
}

#[wasm_bindgen]
impl BfiEngine {
    /// Open a backend: `webgpu` (adapter + device, `shader-f16` when offered; rejects
    /// `webgpu_unavailable: <reason>` without an adapter), `cpu`, or `auto` (default): the
    /// GPU when an adapter exists, else the CPU; with a GPU, a file its loader refuses by the
    /// header loads on the CPU. `webgpu` rejects such a file.
    pub async fn create(
        #[wasm_bindgen(unchecked_param_type = "BfiCreateOptions")] options: Option<Object>,
    ) -> Result<BfiEngine, JsValue> {
        console_error_panic_hook::set_once();
        bfi_engine::add_entropy(js::random_bits());
        let raw = options.as_ref().map(|o| js::get(o, "backend")).filter(js::present);
        let name = raw.map(|v| v.as_string().unwrap_or_else(|| format!("{v:?}")));
        let choice = BackendChoice::parse(name.as_deref()).map_err(js_error)?;
        let device = open(choice).await?;
        Ok(BfiEngine {
            state: Rc::new(RefCell::new(EngineState::new(device))),
        })
    }

    /// Where the loaded model runs; before a load and after `unload`, the backend `create`
    /// opened. On an `auto` engine it can change with every `load` (see
    /// `BfiModelInfo.fallback`), so read it after the load, not once.
    #[wasm_bindgen(getter, unchecked_return_type = "BfiBackend")]
    pub fn backend(&self) -> String {
        self.state.borrow().backend().to_string()
    }

    /// Every backend's capabilities; requests a WebGPU adapter only — no device — so it
    /// is safe on every capability check.
    #[wasm_bindgen(unchecked_return_type = "Promise<BfiSupport>")]
    pub fn support() -> Promise {
        future_to_promise(async { Ok(js::to_js(&support::probe().await.to_json())) })
    }

    /// Predict the context `load` will serve for a model shape, before
    /// downloading it (pure; same function the engine uses). WebGPU defaults:
    /// `kvBudgetBytes` 2 GiB, `f16` false, buffer cap 128 MiB (WebGPU's
    /// guaranteed binding); the cap is `min(maxStorageBufferBindingSizeBytes,
    /// maxBufferSizeBytes ?? maxBufferBytes)` of whichever are given, exactly as
    /// `load` caps the adapter. `backend: 'cpu'`: f32 KV, 512 MiB default budget, no
    /// cap. The engine may serve less if a WebGPU allocation fails.
    #[wasm_bindgen(js_name = contextFor)]
    pub fn context_for(
        #[wasm_bindgen(unchecked_param_type = "BfiContextShape")] shape: Object,
    ) -> f64 {
        js::to_json(&shape).map_or(0, |s| context_for(&s, &HostProfile::WASM)) as f64
    }

    /// Load a GGUF streamed by the host (the host owns download + cache).
    /// Weights stay packed — one GPU buffer per tensor, or packed in wasm memory.
    /// Rejects with `gpu_out_of_memory:` when the GPU has no memory left for the weights or
    /// the smallest KV cache: the file may load on the GPU later, and on the CPU now (an `auto`
    /// engine does not do that itself). What the load had placed is freed. A file the GPU cannot
    /// run at all has another prefix or, under `auto`, a `fallback`.
    #[wasm_bindgen(unchecked_return_type = "Promise<BfiModelInfo>")]
    pub fn load(
        &self,
        #[wasm_bindgen(unchecked_param_type = "ReadableStream<Uint8Array>")] chunks: Object,
        #[wasm_bindgen(js_name = totalBytes)] total_bytes: f64,
        #[wasm_bindgen(js_name = onProgress, unchecked_param_type = "(loaded: number, total: number) => void")]
        on_progress: Option<Function>,
        #[wasm_bindgen(unchecked_param_type = "BfiLoadOptions")] options: Option<Object>,
    ) -> Promise {
        let mut opts = LoadOptions::from_json(options.as_ref().and_then(|o| js::to_json(o)).as_ref());
        // The draft's bytes are a second stream (a stream does not survive `to_json`); a
        // `draftModel` without `chunks` is no draft.
        let draft_chunks: Option<Object> = options
            .as_ref()
            .map(|o| js::get(o, "draftModel"))
            .filter(js::present)
            .map(|d| js::get(&d, "chunks"))
            .filter(js::present)
            .map(Object::from);
        if draft_chunks.is_none() {
            opts.draft_model = None;
        }
        // The adapter's safetensors are a stream too, read BEFORE the primary's (the merge
        // runs as the base streams in). Unlike a draft, an adapter without bytes is refused:
        // the base must never be served in its place.
        let adapter_chunks: Option<Object> = options
            .as_ref()
            .map(|o| js::get(o, "loraAdapter"))
            .filter(js::present)
            .map(|a| js::get(&a, "chunks"))
            .filter(js::present)
            .map(Object::from);
        let adapter_missing = opts.lora_adapter.is_some() && adapter_chunks.is_none();
        let state = self.state.clone();
        future_to_promise(async move {
            if adapter_missing {
                return Err(js_error(error(Kind::AdapterRefused, "loraAdapter.chunks (adapter_model.safetensors) is required")));
            }
            let device = state.borrow_mut().begin_load().map_err(js_error)?;
            let mut progress = |loaded: f64, total: f64| {
                if let Some(cb) = &on_progress {
                    let _ = cb.call2(&JsValue::NULL, &JsValue::from_f64(loaded), &JsValue::from_f64(total));
                }
            };
            let first = adapter_chunks.as_ref().unwrap_or(&chunks);
            let result = match StreamSource::new(first).and_then(|mut s| {
                if adapter_chunks.is_some() {
                    s.then(&chunks)?;
                }
                if let Some(d) = &draft_chunks {
                    s.then(d)?;
                }
                Ok(s)
            }) {
                Ok(mut source) => {
                    let load = EngineState::load(&device, &HostProfile::WASM, &mut source, total_bytes, &mut progress, opts);
                    let r = Rechecked::new(load).await;
                    source.release();
                    r
                }
                Err(e) => Err(e),
            };
            let info = state.borrow_mut().finish_load(result).map_err(js_error)?;
            Ok(js::to_js(&info.to_json()))
        })
    }

    /// OpenAI `chat.completions` request JSON → OpenAI chunk JSON strings via
    /// `onChunk` (when `stream: true`); resolves with the final completion JSON
    /// (`usage`, `finish_reason`, `tool_calls`). Rejects with `aborted` on `signal`.
    #[wasm_bindgen(unchecked_return_type = "Promise<string>")]
    pub fn chat(
        &self,
        #[wasm_bindgen(js_name = requestJson)] request_json: String,
        #[wasm_bindgen(js_name = onChunk, unchecked_param_type = "(chunkJson: string) => void")]
        on_chunk: Function,
        #[wasm_bindgen(unchecked_param_type = "AbortSignal")] signal: Option<Object>,
    ) -> Promise {
        let state = self.state.clone();
        future_to_promise(async move {
            let mut loaded = state.borrow_mut().begin_chat().map_err(js_error)?;
            let mut emit = |chunk: &str| {
                on_chunk
                    .call1(&JsValue::NULL, &JsValue::from_str(chunk))
                    .map(|_| ())
                    .map_err(|e| error(Kind::Engine, format!("onChunk threw: {e:?}")))
            };
            // Stop at the next step on the signal, an unload, or a lost device.
            let stop = || js::aborted(signal.as_ref()) || state.borrow().should_stop();
            let result = Rechecked::new(EngineState::chat(&mut loaded, &request_json, &WebHost, &mut emit, &stop)).await;
            state
                .borrow_mut()
                .finish_chat(loaded, result)
                .map(JsValue::from)
                .map_err(js_error)
        })
    }

    /// OpenAI `embeddings` request JSON (`{ input: string | string[] }`) → the embeddings JSON
    /// string: the model's last-token hidden state, L2-normalised, with `bfi.dimensions` /
    /// `bfi.pooling` / `bfi.revision` naming the recipe. Needs a model on the CPU: an engine
    /// created with `backend: 'cpu'`, or an `auto` engine whose `backend` is `cpu` after the
    /// load; rejects `aborted` on `signal`.
    #[wasm_bindgen(unchecked_return_type = "Promise<string>")]
    pub fn embed(
        &self,
        #[wasm_bindgen(js_name = requestJson)] request_json: String,
        #[wasm_bindgen(unchecked_param_type = "AbortSignal")] signal: Option<Object>,
    ) -> Promise {
        let state = self.state.clone();
        future_to_promise(async move {
            let mut loaded = state.borrow_mut().begin_chat().map_err(js_error)?;
            let stop = || js::aborted(signal.as_ref()) || state.borrow().should_stop();
            let result = Rechecked::new(EngineState::embed(&mut loaded, &request_json, &WebHost, &stop)).await;
            state
                .borrow_mut()
                .finish_chat(loaded, result)
                .map(JsValue::from)
                .map_err(js_error)
        })
    }

    /// Drop the model and its memory. During a `chat`, the chat rejects with
    /// `aborted` and the model is dropped when it unwinds.
    pub fn unload(&self) {
        self.state.borrow_mut().unload();
    }
}
