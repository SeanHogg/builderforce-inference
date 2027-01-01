//! `bfi-engine`: the `BfiEngine` contract (Builderforce spec 34 §3.1) with the host
//! taken out — everything `bfi-web` (wasm-bindgen, the browser and Node workers) and
//! `bfi-node` (napi, the editor's extension host) share:
//!
//! - [`state`]: the engine's exclusive load / chat / unload state machine.
//! - [`device`]: the backend an engine owns (the GPU-resident engine, or the CPU).
//! - [`stream`] → [`loader`]: a host's GGUF byte chunks → packed tensors on the backend.
//!   Under `auto`, `load_auto` picks the backend by the file's header ([`fallback`]). With
//!   `modelPath` (native), `load_file` reads the weights from the file instead.
//! - [`experts`]: a mixture-of-experts model's experts, in memory or read from that file.
//!   `expert_sizes` (native) says what they take before a load.
//! - [`fit`] (native): the load's own memory plan of a model file, before a host downloads it.
//! - [`adapter`]: `loraAdapter`, a PEFT LoRA adapter merged into the model at load.
//! - [`runner`] + [`chat`]: OpenAI `chat.completions` → `bfi_runtime::openai` turn →
//!   chunk JSON.
//! - [`embed`]: OpenAI `embeddings` → the model's last-token hidden state (CPU backend).
//! - [`plan`]: `contextFor`, the served-context prediction.
//! - [`support`]: the capability record's shape (each host probes its own facts).
//! - [`errors`]: stable message prefixes.
//!
//! What differs per host is a [`Host`] (clock + yield), a [`ByteSource`] (where the GGUF
//! bytes come from), a [`HostProfile`] (the CPU backend's memory rules) and how its
//! device is opened. The glue crates own exactly those.

mod adapter;
mod chat;
mod cpu_passes;
mod device;
mod draft;
mod embed;
mod errors;
#[cfg(not(target_arch = "wasm32"))]
mod expert_sizes;
mod experts;
mod fallback;
#[cfg(not(target_arch = "wasm32"))]
mod fit;
mod host;
#[cfg(feature = "webgpu")]
mod load_auto;
// A browser has no files.
#[cfg(not(target_arch = "wasm32"))]
mod load_file;
#[cfg(feature = "webgpu")]
mod load_gpu;
mod load_host;
mod load_options;
mod loader;
mod plan;
mod runner;
mod state;
mod stream;
mod support;
#[cfg(test)]
mod test_support;

pub use adapter::{LoraSpec, LoraSummary};
pub use device::{BackendChoice, Device, NoGpu};
pub use draft::{Draft, DraftSpec, DraftStatus};
pub use errors::{classify, error, EngineError, Kind};
#[cfg(not(target_arch = "wasm32"))]
pub use expert_sizes::expert_sizes;
pub use fallback::Fallback;
#[cfg(not(target_arch = "wasm32"))]
pub use fit::fit;
pub use host::{Host, HostProfile};
pub use load_options::{KvDtype, LoadOptions, DEFAULT_PREFIX_CACHE_BYTES, WASM_MAX_PREFIX_CACHE_BYTES};
pub use loader::{Loaded, ModelInfo};
pub use plan::context_for;
pub use state::EngineState;
pub use stream::ByteSource;
pub use support::{AdapterInfo, CpuInfo, Support};
/// What [`Loaded::stop_on`] gives.
pub use bfi_models::StopCheck;
/// For a host whose standard library has no random source: a browser.
pub use bfi_runtime::add_entropy;
