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

#[wasm_bindgen(typescript_custom_section)]
const TS_TYPES: &'static str = r#"
export type BfiBackend = "webgpu" | "cpu";
export interface BfiCreateOptions {
  /** `auto` (default): WebGPU when an adapter exists, else the CPU. */
  backend?: BfiBackend | "auto";
}
export interface BfiModelInfo {
  arch: string; backend: BfiBackend; contextTokens: number; vocab: number; params: number; kvF16: boolean;
  /** Present when `load` was given a `draftModel`: whether speculative decoding can use it. */
  draftModel?: BfiDraftModelInfo;
  /** Present when `load` merged a `loraAdapter`: how many tensors it changed, its rank and scale. */
  loraAdapter?: BfiLoraAdapterInfo;
  /** Present whenever an `auto` engine loaded this file on the CPU, so also with every model of
   *  one that has no GPU. `code` is why. About the machine: `no_gpu` (the machine, the browser or
   *  this build offers none, or a driver is missing or cannot be loaded: wgpu does not tell them
   *  apart) or `gpu_unavailable` (there is one, and it did not open; `detail` is the error).
   *  About the file, which the GPU loader refuses by its header: `unsupported_architecture`,
   *  `unsupported_type`, `gpu_buffer_limit` (a matrix over the device's largest buffer),
   *  `adapter_refused` (a merged target over it), or another error prefix. A GPU that runs out
   *  of memory during the load is not a fallback: see `load`. */
  fallback?: { code: string; detail: string }
}
export interface BfiLoraAdapterInfo { targets: number; rank: number; scale: number }
/** A PEFT LoRA adapter merged into the model at load (on WebGPU merged on the CPU and uploaded
 *  as F16; a merged target over the device's buffer limit is refused with `adapter_refused:`).
 *  A refused adapter fails the load: the base is never served in its place. */
export interface BfiLoraAdapter {
  /** `adapter_model.safetensors`, read BEFORE the primary GGUF. */
  chunks: ReadableStream<Uint8Array>;
  totalBytes: number;
  /** The parsed `adapter_config.json` (`r`, `lora_alpha`, `target_modules`, …). */
  config: Record<string, unknown>;
  /** The base architecture the adapter was trained for (a manifest's `architecture`); checked against the GGUF. */
  architecture?: string
}
/** A `draftModel`'s outcome: loaded, or refused (`refused` starts `draft_vocab_mismatch:` when its
 *  vocabulary is not the target's, `gpu_out_of_memory:` when the GPU had no room left for it,
 *  `load_failed:` when its stream was bad). Never a failed load. */
export type BfiDraftModelInfo =
  | { loaded: true; arch: string; params: number }
  | { loaded: false; refused: string };
/** A second GGUF for speculative decoding: the same source shape `load` takes for the primary. */
export interface BfiDraftModel {
  /** The draft's GGUF bytes, read after the primary's. Its tokenizer/vocab must be the target's. */
  chunks: ReadableStream<Uint8Array>;
  totalBytes: number
}
export interface BfiLoadOptions {
  /** Total KV-cache budget. Default 2 GiB on WebGPU, 512 MiB on the CPU. */
  kvBudgetBytes?: number;
  /** Host-memory budget of the shared prefix cache (K/V rows + logits of earlier prompts,
   *  so a repeated or extended conversation skips its prefill). Default 1 GiB natively,
   *  256 MiB in wasm (requests above 1 GiB are clamped there). `0` disables reuse. */
  prefixCacheBudgetBytes?: number;
  /** KV-cache element type. On the CPU it is the cache's type (`f16` halves it; `q8_0`, CPU
   *  only, stores 34 bytes per 32 values), so the same `kvBudgetBytes` serves more context;
   *  a head dim that is not whole blocks stays f32. On the GPU `f16` / `f32` override the
   *  adapter's choice (`f16` without `shader-f16` falls back to `f32`, no error) and `q8_0`
   *  keeps the adapter's choice. Unset: `BFI_KV_TYPE` (native) or f32 on the CPU, the
   *  adapter's choice on the GPU. */
  kvDtype?: "f16" | "f32" | "q8_0";
  /** Tokens per KV page of the prefix cache. `0` (default) keeps whole snapshots; above 0 a
   *  KV-only model's cached sequences are fixed-size pages shared between conversations
   *  (stored once, evicted per page), and `reusedPrefixTokens` is a whole number of pages.
   *  Recurrent-state models stay whole snapshots. */
  kvPageTokens?: number;
  /** A smaller model sharing the target's tokenizer, loaded beside it for speculative decoding
   *  (`chat` requests then pass `speculative: { draftLen }`). `info.draftModel` reports it. A draft
   *  with a different vocabulary is refused (`draft_vocab_mismatch:`) and decoding stays plain. */
  draftModel?: BfiDraftModel;
  /** A LoRA adapter merged into the primary model as it streams in. `info.loraAdapter` reports it. */
  loraAdapter?: BfiLoraAdapter
}

/** `chat()` request fields beyond OpenAI's. */
export interface BfiChatRequestExtras {
  /** Speculative decoding: the draft model proposes `draftLen` (1-16) tokens per round and the
   *  target verifies them in one pass. Greedy output is token-identical to plain decode; with
   *  `temperature` > 0 the output distribution is the target's. Absent or 0 = plain decode. */
  speculative?: { draftLen: number }
}

/** Fields `chat()`'s final completion JSON adds to the OpenAI `chat.completion` shape. */
export interface BfiChatResultExtras {
  /** Prompt tokens served from the prefix cache on this call (0 on a miss). Also
   *  reported as `usage.prompt_tokens_details.cached_tokens`. */
  reusedPrefixTokens: number;
  /** Present when speculation ran: draft tokens proposed, and how many the target accepted. */
  speculative?: { proposed: number; accepted: number };
  /** Present when the request asked for speculation but it did not run: `no_draft_model`
   *  (none loaded, or it was refused) or `recurrent_state` (the model cannot roll back). */
  speculativeDisabled?: "no_draft_model" | "recurrent_state"
}
/** The recipe `embed()` makes its vectors by. A store of vectors is valid for one `revision`. */
export interface BfiEmbeddingRecipe { revision: string; pooling: "last-token"; normalised: boolean }
/** `embed()`'s response: the OpenAI `list` of `embedding` objects, plus the recipe that made them. */
export interface BfiEmbeddingsResult {
  object: "list";
  data: Array<{ object: "embedding"; index: number; embedding: number[] }>;
  usage: { prompt_tokens: number; total_tokens: number };
  /** What a host builds the store's fingerprint from — read, never assumed. */
  bfi: BfiEmbeddingRecipe & { dimensions: number }
}
export interface BfiContextShape {
  layers: number; kvHeads: number; headDim: number; trainedContext: number;
  /** Of `layers`, those without a K/V cache: a `qwen35` file's delta layers, 3 of every 4.
   *  Default 0. */
  recurrentLayers?: number;
  /** Bytes one of them keeps per conversation, out of the same budget:
   *  `4 · (V · d² + (conv_kernel - 1) · (2 · K + V) · d)`, from the header's `qwen35.ssm.*`
   *  (V = time_step_rank, K = group_count, d = state_size). Default 0. */
  recurrentLayerBytes?: number;
  /** Which backend's rule to apply (default `webgpu`). `cpu`: f32 KV, no buffer cap,
   *  512 MiB default budget — what a CPU `load` serves. */
  backend?: BfiBackend;
  kvBudgetBytes?: number; f16?: boolean;
  maxStorageBufferBindingSizeBytes?: number;
  maxBufferSizeBytes?: number;
  /** @deprecated Alias of maxBufferSizeBytes (as in BfiSupport); min-ed with the binding limit. */
  maxBufferBytes?: number;
}
export interface BfiWebGpuSupport {
  supported: boolean; reason?: string;
  maxBufferBytes: number; maxStorageBufferBindingSizeBytes: number; f16: boolean;
  /** The GGUF `general.architecture` values this backend's `load` accepts: refuse any other
   *  before downloading it. Empty only when the backend is not supported here. It covers
   *  `BfiEngine` alone (the `bfi` CLI and server accept more), and a listed family can still
   *  have files `load` refuses, with its own error. */
  architectures: string[];
  /** The GGML types `load` accepts for a file's weight matrices (every tensor of two or more
   *  dimensions, the embedding and the output head included), by name: `Q4_K`, not the
   *  file-level `Q4_K_M`. A norm may have any type. Empty as `architectures` is. */
  weightTypes: string[]
}
export interface BfiCpuSupport {
  supported: true;
  /** As in {@link BfiWebGpuSupport}. */
  architectures: string[];
  /** As in {@link BfiWebGpuSupport}. */
  weightTypes: string[];
  /** Built with WebAssembly SIMD128. */
  simd: boolean;
  /** Threads the kernels run on (1: single-threaded build). */
  threads: number;
  /** The CPU backend's default KV budget. */
  kvBudgetBytes: number;
  /** The memory the CPU backend may plan to use: min(wasm32's 4 GiB, half the device's
   *  RAM; an unreported RAM reads as 2 GiB). Weights + KV + working set must fit. */
  maxMemoryBytes: number;
  /** `navigator.deviceMemory` in bytes, where the browser reports it. */
  deviceMemoryBytes?: number
}
export interface BfiSupport {
  /** Top level = the WebGPU adapter, unchanged since version 2. */
  contractVersion: 2; supported: boolean; reason?: string;
  maxBufferSizeBytes: number; maxStorageBufferBindingSizeBytes: number;
  /** @deprecated Use maxBufferSizeBytes. */
  maxBufferBytes: number; requestedPowerPreference: string; f16: boolean;
  backends: { webgpu: BfiWebGpuSupport; cpu: BfiCpuSupport };
  /** The recipe of this engine's `embed()`, before any model is loaded: the same values as `bfi`
   *  in its response. Fixed when the engine was built; it needs no adapter, but this promise also
   *  waits for the adapter probe. It names the recipe and does not say `embed()` is available: a
   *  model on the GPU rejects it. Absent in engines older than the field. */
  embedding?: BfiEmbeddingRecipe
}
"#;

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
