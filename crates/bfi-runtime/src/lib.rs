//! Tokenizer, chat templates, sampler, model store, fit math, and generate loop.
//!
//! Everything except the model store compiles for wasm32 (the browser engine
//! `bfi-web` uses the tokenizer, templates, sampler, tools and [`openai`]).

mod artifact_path;
mod byte_level;
mod chat;
mod draft_sync;
mod engine;
mod expert_memory;
mod fit;
mod jinja_compat;
mod json_scan;
pub mod openai;
pub mod output_constraint;
mod prompt_error;
mod sample;
// The model store is the filesystem (`~/.builderforce/models`); browsers have none.
#[cfg(not(target_arch = "wasm32"))]
mod store;
// Tenant artifact manifests beside the store's models (own-model spec §2).
#[cfg(not(target_arch = "wasm32"))]
pub mod manifest;
// Artifact file digests (`digestAlg`) and verifying a stored artifact against its manifest.
#[cfg(not(target_arch = "wasm32"))]
pub mod digest;
// `own_model.serve` metrics: native timers around a load and a generation.
#[cfg(not(target_arch = "wasm32"))]
pub mod serve_metrics;
// `BFI_BACKEND=fastest`: CPU or GPU, by a measurement kept in the user's directory.
#[cfg(not(target_arch = "wasm32"))]
pub mod device_choice;
#[cfg(test)]
mod test_work;
mod tokenize;
mod tools;

pub use chat::{
    apply_chat_template, chat_prompt, chatml_prompt, render_prompt, render_template, ChatMessage, ChatPrompt, ChatTemplate,
    OnceReport, TemplateLimits,
};
pub use draft_sync::{check_draft_vocab, resync_keep};
pub use engine::{
    mix_decode, run_queued, DeviceReport, DeviceUsage, Engine, EngineOptions, FeatureState, ForwardOnlyRun, GreedyTrace, LoraDir, SpecDraft,
    SpecLookup, SpecStats, TextEvent, TokenEvent, Verdict, DEFAULT_PREFIX_CACHE_BYTES,
};
pub use bfi_prefix::{Hit as PrefixHit, PrefixCache};
/// A refused LoRA adapter, typed, and the name of the configuration file one is read from,
/// for hosts of the engine (`bfi serve`).
pub use bfi_models::{lora::ADAPTER_CONFIG_FILE, LoraError};
/// The architectures that take one.
pub use bfi_models::lora::LORA_ARCHITECTURES;
/// Where the experts of a mixture-of-experts model are: in memory, or read from disk.
pub use expert_memory::{Experts, CPU_MEMORY_EXCEEDED};
/// Whether a model needs the memory of the one a host holds, and why one that does not fit was
/// refused.
#[cfg(not(target_arch = "wasm32"))]
pub use expert_memory::choice::{needs_the_room, HeldModel, MemoryRefusal};
/// Where a host that loads models itself puts the experts of one.
#[cfg(not(target_arch = "wasm32"))]
pub use expert_memory::{choice::{place_experts, HostPlan, Place}, limits::Limits, setting::ExpertMemory};
/// For a host to check when it starts, as [`check_backend_env`].
#[cfg(not(target_arch = "wasm32"))]
pub use expert_memory::setting::check_expert_memory_env;
pub use bfi_models::{ExpertSizes, ExpertStats, ExpertTimes, ExpertUse};
pub use fit::{fit, format_bytes, FitBreakdown, FitReport, FitShape, RUNTIME_OVERHEAD_BYTES};
pub use prompt_error::PromptError;
/// For a host to check when it starts, before a model needs the backend.
pub use bfi_core::check_backend_env;
pub use sample::{add_entropy, apply_constraint, fresh_seed, grammar_supported, sample, token_pieces, RequestSeed, SampleParams};
#[cfg(not(target_arch = "wasm32"))]
pub use store::{
    aliases, list_models, list_models_in, match_quant_file, model_path, model_path_with, models_dir, models_led_to, name_lookups,
    named_model, names_quant, options_with_adapter, reported_aliases, reported_aliases_in, scan_store, AliasMap,
    InstalledModel, Resolved, StoreRefusal, StoreScan, Unresolved, BASE_MISSING_HINT,
};
pub use tokenize::{mark_cut, EmbedInput, EmbedRefusal, Tokenizer};
pub use openai::{content_text, to_chat_messages, ChatPlan, ChatRequest, ChatTurn, IncomingMessage};
pub use output_constraint::{apply_output_constraint, parse_output_constraint, OutputConstraint, JSON_SCHEMA_UNSUPPORTED};
pub use tools::{
    apply_tools, parse_tool_calls, parse_tool_choice, parse_tool_specs, prepend_tools_block,
    tools_system_block, OfferedTools, ParsedToolCall, ToolChoice, ToolSpec,
};
