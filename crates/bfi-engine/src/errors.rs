//! Errors with stable message prefixes (spec 34 §3.1). Hosts branch on
//! `err.message.startsWith(prefix)`, so these strings are contract — every glue crate
//! turns an [`EngineError`] into its realm's `Error` with exactly [`EngineError`]'s
//! `Display` as the message.

use std::fmt::{self, Display};

#[cfg(feature = "webgpu")]
use bfi_core::resident::ResidentError;
use bfi_gguf::GgufError;
use bfi_models::gpu_codes;
use bfi_runtime::{EmbedRefusal, PromptError, CPU_MEMORY_EXCEEDED};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// No WebGPU adapter / device, or the device was lost (create a new engine).
    WebgpuUnavailable,
    /// The GPU's memory was full when a load or a turn needed more: what was asked for may
    /// fit later, or on the CPU now. A load that ends so has freed what it had placed.
    GpuOutOfMemory,
    /// A tensor type the WebGPU engine cannot run (names the tensor).
    UnsupportedType,
    /// A matrix of the file is over the device's largest buffer (names the tensor): this
    /// device cannot hold it, however much memory is free.
    GpuBufferLimit,
    /// Prompt (+ generation) does not fit the loaded context.
    ContextExceeded,
    /// The request's `AbortSignal` fired (or `unload()` was called mid-chat).
    Aborted,
    /// Malformed `chat` request JSON or fields.
    InvalidRequest,
    /// `chat` before `load`.
    NotLoaded,
    /// `load` / `chat` while another `load` / `chat` is running.
    Busy,
    /// The GGUF stream was truncated, malformed, or not a supported architecture.
    LoadFailed,
    /// CPU backend: packed weights + KV cache would not fit the host's memory ceiling.
    CpuMemoryExceeded,
    /// A `draftModel` whose vocabulary is not the target's: refused, the engine keeps
    /// running non-speculatively (reported in `load`'s `draftModel`, never a failed load).
    DraftMismatch,
    /// A `loraAdapter` that cannot be applied over this base (malformed, an unsupported
    /// option or target, another architecture, a rank / shape mismatch, or a merged target
    /// over the WebGPU device's buffer limit): the load fails rather than serve the base
    /// without it.
    AdapterRefused,
    /// `embed` with a file whose header asks for another end token or pooling than bfi's, or
    /// whose matrices are of the wrong type for its model ([`EmbedRefusal`]). The same model
    /// still chats.
    EmbeddingRefused,
    /// Anything else (GPU readback, tokenizer).
    Engine,
}

impl Kind {
    pub fn prefix(self) -> &'static str {
        match self {
            Kind::WebgpuUnavailable => gpu_codes::WEBGPU_UNAVAILABLE,
            Kind::GpuOutOfMemory => gpu_codes::GPU_OUT_OF_MEMORY,
            Kind::UnsupportedType => gpu_codes::UNSUPPORTED_TYPE,
            Kind::GpuBufferLimit => gpu_codes::GPU_BUFFER_LIMIT,
            Kind::ContextExceeded => "context_exceeded",
            Kind::Aborted => "aborted",
            Kind::InvalidRequest => "invalid_request",
            Kind::NotLoaded => "not_loaded",
            Kind::Busy => "busy",
            Kind::LoadFailed => "load_failed",
            Kind::CpuMemoryExceeded => CPU_MEMORY_EXCEEDED,
            Kind::DraftMismatch => "draft_vocab_mismatch",
            Kind::AdapterRefused => bfi_models::lora::ADAPTER_REFUSED,
            Kind::EmbeddingRefused => "embedding_refused",
            Kind::Engine => "engine_error",
        }
    }
}

/// An engine failure. `Display` is the contract message: `<prefix>: <msg>`, or the bare
/// word `aborted`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError {
    pub kind: Kind,
    text: String,
    /// A load onto the CPU ended so.
    on_cpu: bool,
}

impl EngineError {
    /// The message without its prefix.
    pub(crate) fn detail(&self) -> &str {
        strip_prefix(self.kind, &self.text)
    }

    /// The error of a load onto the CPU: a GPU the engine also has no part in it.
    pub(crate) fn on_cpu(self) -> Self {
        Self { on_cpu: true, ..self }
    }

    pub(crate) fn is_on_cpu(&self) -> bool {
        self.on_cpu
    }

    /// The same error with `note` in parentheses after its message.
    pub(crate) fn noting(self, note: impl Display) -> Self {
        Self { text: format!("{} ({note})", self.text), ..self }
    }
}

impl Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl std::error::Error for EngineError {}

/// `<prefix>: <msg>`; `aborted` with no message is the bare word.
pub fn error(kind: Kind, msg: impl Display) -> EngineError {
    let msg = msg.to_string();
    let text = if kind == Kind::Aborted && msg.is_empty() {
        kind.prefix().to_string()
    } else {
        format!("{}: {}", kind.prefix(), strip_prefix(kind, &msg))
    };
    EngineError { kind, text, on_cpu: false }
}

/// Inner messages already carrying the prefix (e.g. `context_exceeded: …` from
/// bfi-models / bfi-runtime) are not doubled.
fn strip_prefix(kind: Kind, msg: &str) -> &str {
    msg.strip_prefix(kind.prefix())
        .and_then(|r| r.strip_prefix(':'))
        .map(str::trim_start)
        .unwrap_or(msg)
}

/// Classify an engine error, falling back to `default`.
pub fn classify(default: Kind, e: &anyhow::Error) -> EngineError {
    // The one refusal lookup `bfi serve` runs too.
    if let Some(refusal) = bfi_models::LoraError::in_chain(e) {
        return error(Kind::AdapterRefused, refusal);
    }
    if let Some(refusal) = EmbedRefusal::in_chain(e) {
        return error(Kind::EmbeddingRefused, refusal);
    }
    for cause in e.chain() {
        if cause.is::<bfi_models::PassStopped>() {
            return error(Kind::Aborted, "");
        }
        if let Some(refused) = cause.downcast_ref() {
            return prompt_error(refused);
        }
        #[cfg(feature = "webgpu")]
        if let Some(r) = cause.downcast_ref::<ResidentError>() {
            if let Some(kind) = gpu_kind(r) {
                return error(kind, r);
            }
        }
        if let Some(GgufError::UnknownGgmlType { .. }) = cause.downcast_ref::<GgufError>() {
            return error(Kind::UnsupportedType, cause);
        }
    }
    let msg = format!("{e:#}");
    if msg.starts_with(bfi_models::CONTEXT_EXCEEDED) {
        return error(Kind::ContextExceeded, msg);
    }
    error(default, msg)
}

/// A request only its sender can change: what `bfi serve` answers with a 400.
pub fn prompt_error(refused: impl std::borrow::Borrow<PromptError>) -> EngineError {
    let refused = refused.borrow();
    let kind = match refused {
        PromptError::OverContext { .. } => Kind::ContextExceeded,
        PromptError::Unsatisfiable | PromptError::Template(_) | PromptError::Refused(_) | PromptError::Tokenize(_) => Kind::InvalidRequest,
    };
    error(kind, refused)
}

#[cfg(feature = "webgpu")]
/// The kind a resident-GPU error has wherever it happens; `None`: the caller's.
fn gpu_kind(e: &ResidentError) -> Option<Kind> {
    let code = gpu_codes::gpu_code(e)?;
    [Kind::WebgpuUnavailable, Kind::GpuOutOfMemory, Kind::UnsupportedType, Kind::GpuBufferLimit]
        .into_iter()
        .find(|kind| kind.prefix() == code)
}

#[cfg(feature = "webgpu")]
/// A resident-GPU error under its own kind ([`gpu_kind`]), else `default`.
pub fn gpu_error(default: Kind, e: &ResidentError) -> EngineError {
    error(gpu_kind(e).unwrap_or(default), e)
}

pub fn gguf(e: GgufError) -> EngineError {
    match e {
        GgufError::UnknownGgmlType { .. } | GgufError::UnknownGgmlTypeId(_) => {
            error(Kind::UnsupportedType, e)
        }
        other => error(Kind::LoadFailed, other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_carry_the_contract_prefix_once() {
        assert_eq!(error(Kind::Busy, "x").to_string(), "busy: x");
        assert_eq!(error(Kind::Aborted, "").to_string(), "aborted");
        assert_eq!(
            error(Kind::ContextExceeded, "context_exceeded: 10 > 8").to_string(),
            "context_exceeded: 10 > 8"
        );
    }

    #[cfg(feature = "webgpu")]
    #[test]
    fn regression_a_full_gpu_has_its_own_prefix_and_a_refused_buffer_does_not() {
        // regression: both were `load_failed`.
        let gpu = |e: ResidentError| {
            let direct = gpu_error(Kind::LoadFailed, &e);
            assert_eq!(classify(Kind::LoadFailed, &anyhow::Error::from(e).context("load")).kind, direct.kind);
            direct.to_string()
        };
        let full = gpu(ResidentError::OutOfMemory("weight upload: Out of Memory".into()));
        assert_eq!(full, "gpu_out_of_memory: the GPU ran out of memory: weight upload: Out of Memory");
        assert!(gpu(ResidentError::Allocation("weight upload: too large".into())).starts_with("load_failed: "));
        assert!(gpu(ResidentError::DeviceLost("reset".into())).starts_with("webgpu_unavailable: "));
    }

    #[cfg(feature = "webgpu")]
    #[test]
    fn every_code_of_a_gpu_error_is_a_kinds_prefix() {
        let limit = ResidentError::BufferLimit { tensor: "t".into(), bytes: 8, limit: 4 };
        let ty = ResidentError::UnsupportedType { tensor: "t".into(), id: 99, type_name: "unknown".into() };
        let lost = ResidentError::DeviceLost("reset".into());
        for (e, kind) in [(limit, Kind::GpuBufferLimit), (ty, Kind::UnsupportedType), (lost, Kind::WebgpuUnavailable)] {
            assert_eq!(gpu_kind(&e), Some(kind));
        }
        assert_eq!(gpu_kind(&ResidentError::Readback("x".into())), None);
    }

    #[test]
    fn regression_a_prompt_the_model_cannot_take_is_the_requests_fault() {
        // regression: a text without tokens was an `engine_error`, as a broken model file is.
        let of = |e: anyhow::Error| classify(Kind::Engine, &e.context("tokenize")).to_string();
        assert_eq!(of(PromptError::Tokenize(anyhow::anyhow!("no token")).into()), "invalid_request: no token");
        let over = PromptError::OverContext { tokens: 9, n_ctx: 8 };
        assert_eq!(of(over.into()), "context_exceeded: prompt is 9 tokens; the loaded context is 8");
        assert_eq!(of(anyhow::anyhow!("no merge")), "engine_error: tokenize: no merge");
    }

    #[test]
    fn a_file_not_for_bfis_embedding_has_a_code_of_its_own() {
        let e = anyhow::Error::from(EmbedRefusal::NoEndToken).context("tokenize");
        let classified = classify(Kind::Engine, &e);
        assert_eq!(classified.kind, Kind::EmbeddingRefused);
        assert_eq!(classified.to_string(), EmbedRefusal::NoEndToken.to_string(), "the message bfi serve answers, its code once");
    }

    #[test]
    fn regression_a_lora_refusal_anywhere_in_the_chain_is_adapter_refused() {
        let refusal = bfi_models::LoraError::MissingTensor { tensor: "blk.9.attn_q.weight".into(), key: "k".into() };
        let e = anyhow::Error::from(refusal).context("loading architecture 'qwen3'");
        let classified = classify(Kind::LoadFailed, &e);
        assert_eq!(classified.kind, Kind::AdapterRefused);
        assert_eq!(classified.to_string(), "adapter_refused: lora: base has no tensor blk.9.attn_q.weight for adapter weight k");
    }

    #[test]
    fn regression_an_architecture_refusal_carries_the_hosts_code_under_adapter_refused() {
        let refusal = bfi_models::LoraError::ArchitectureMismatch { adapter: "qwen35".into(), base: "qwen3".into() };
        let classified = classify(Kind::LoadFailed, &anyhow::Error::from(refusal.clone()).context("load"));
        assert_eq!(
            classified.to_string(),
            "adapter_refused: adapter_architecture_mismatch: adapter is for architecture 'qwen35', the base is 'qwen3'"
        );
        assert_eq!(classified.to_string(), refusal.refused_message(), "the engine and bfi serve answer alike");
    }
}
