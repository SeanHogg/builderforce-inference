//! Why a LoRA adapter was refused. Every refusal names what it checked, so a host can show
//! it as is; `bfi-engine` and `bfi serve` turn it into an `adapter_refused:` message
//! ([`LoraError::refused_message`]).
//!
//! The refusal codes are the ones the TypeScript hosts branch on
//! (`@seanhogg/builderforce-local-inference` `tenantAdapterBase.ts`, `agent-tools`
//! `bfi-host/adapterOpen.ts`, `brain-embedded` `bfiErrors.ts`): spelled once, here.

use thiserror::Error;

/// The prefix of every adapter refusal a host sees (`brain-embedded` maps it to 422).
pub const ADAPTER_REFUSED: &str = "adapter_refused";
/// The adapter's base GGUF is not installed (a store refusal: `adapter_base_missing: …`).
pub const ADAPTER_BASE_MISSING: &str = "adapter_base_missing";
/// The adapter was trained for another architecture than the base it is loaded over, or
/// over a layout bfi does not merge into.
pub const ADAPTER_ARCHITECTURE_MISMATCH: &str = "adapter_architecture_mismatch";
/// `adapter_config.json` is not a JSON object.
pub const ADAPTER_CONFIG_INVALID: &str = "adapter_config_invalid";

#[derive(Debug, Clone, PartialEq, Error)]
pub enum LoraError {
    /// `adapter_config.json` or `adapter_model.safetensors` is not what PEFT writes.
    #[error("lora: malformed adapter: {0}")]
    Malformed(String),
    /// `adapter_config.json` is not JSON, or not an object.
    #[error("{code}: {0}", code = ADAPTER_CONFIG_INVALID)]
    ConfigInvalid(String),
    /// A PEFT feature bfi does not apply (DoRA, `fan_in_fan_out`, trained biases, …).
    #[error("lora: unsupported adapter option: {0}")]
    UnsupportedOption(String),
    /// The base GGUF's architecture is not one bfi applies adapters to.
    #[error("{}: base architecture '{base}' does not take adapters (supported: {supported})", ADAPTER_ARCHITECTURE_MISMATCH)]
    UnsupportedArchitecture { base: String, supported: String },
    /// The adapter was trained for another architecture than the base it is loaded over.
    #[error("{}: adapter is for architecture '{adapter}', the base is '{base}'", ADAPTER_ARCHITECTURE_MISMATCH)]
    ArchitectureMismatch { adapter: String, base: String },
    /// A qwen35 full-attention `q_proj` that also produces the output gate (query+gate,
    /// `out = 2 × n_head × head_dim`): bfi's qwen35 `attn_q` holds no gate rows, and the
    /// GGUF row order of a gated query is not confirmed, so it is never merged.
    #[error("{}: {tensor} is a query+gate q_proj ({adapter_out} rows over the base's {base_out}); bfi's {base} attn_q has no gate rows", ADAPTER_ARCHITECTURE_MISMATCH)]
    GatedQuery { tensor: String, base: String, base_out: usize, adapter_out: usize },
    /// A module the adapter targets that has no bfi tensor (`lm_head`, `embed_tokens`, …).
    #[error("lora: unsupported target module '{module}' (in {key})")]
    UnsupportedTarget { module: String, key: String },
    /// The base GGUF has no tensor for a target (a layer the base does not have).
    #[error("lora: base has no tensor {tensor} for adapter weight {key}")]
    MissingTensor { tensor: String, key: String },
    /// `lora_A` / `lora_B` rank disagrees with `r` or with each other.
    #[error("lora: rank mismatch for {key}: expected r={expected}, got {got}")]
    RankMismatch { key: String, expected: usize, got: usize },
    /// The adapter's `[out, in]` is not the base tensor's.
    #[error("lora: shape mismatch for {tensor}: base is [{base_out}, {base_in}], adapter is [{adapter_out}, {adapter_in}]")]
    ShapeMismatch { tensor: String, base_out: usize, base_in: usize, adapter_out: usize, adapter_in: usize },
    /// Reading the adapter directory failed.
    #[error("lora: {0}")]
    Io(String),
    /// The adapter's base GGUF is not installed: exactly `adapter_base_missing: <base ref>`
    /// (`tenant/<artifactId>` or the hfRepo), nothing after the ref, since a host takes the
    /// rest as the ref to download. Answered as its Display (the
    /// code leading, 503 in `bfi serve`), not as [`LoraError::refused_message`].
    #[error("{code}: {0}", code = ADAPTER_BASE_MISSING)]
    BaseMissing(String),
}

impl LoraError {
    /// The first refusal in `e`'s cause chain: the ONE classification every host runs
    /// (`bfi-engine`'s `classify`, `bfi serve`'s load), so a refusal wrapped in load
    /// context is still a refusal.
    pub fn in_chain(e: &anyhow::Error) -> Option<&LoraError> {
        e.chain().find_map(|cause| cause.downcast_ref::<LoraError>())
    }

    /// `adapter_refused: <refusal>` — the message every host answers a refusal with.
    pub fn refused_message(&self) -> String {
        format!("{ADAPTER_REFUSED}: {self}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusal_codes_are_the_typescript_hosts_codes() {
        assert_eq!(ADAPTER_REFUSED, "adapter_refused");
        assert_eq!(ADAPTER_BASE_MISSING, "adapter_base_missing");
        assert_eq!(ADAPTER_ARCHITECTURE_MISMATCH, "adapter_architecture_mismatch");
        assert_eq!(ADAPTER_CONFIG_INVALID, "adapter_config_invalid");
    }

    #[test]
    fn regression_architecture_refusals_carry_the_architecture_mismatch_code() {
        let mismatch = LoraError::ArchitectureMismatch { adapter: "qwen35".into(), base: "qwen3".into() };
        assert_eq!(
            mismatch.refused_message(),
            "adapter_refused: adapter_architecture_mismatch: adapter is for architecture 'qwen35', the base is 'qwen3'"
        );
        let unsupported = LoraError::UnsupportedArchitecture { base: "llama".into(), supported: "qwen3".into() };
        assert!(unsupported.to_string().starts_with("adapter_architecture_mismatch: base architecture 'llama'"));
        let gated = LoraError::GatedQuery { tensor: "blk.3.attn_q.weight".into(), base: "qwen35".into(), base_out: 4, adapter_out: 8 };
        assert!(gated.to_string().starts_with("adapter_architecture_mismatch: blk.3.attn_q.weight is a query+gate q_proj"));
        assert_eq!(LoraError::ConfigInvalid("x".into()).to_string(), "adapter_config_invalid: x");
    }

    #[test]
    fn regression_a_missing_base_leads_with_the_base_missing_code() {
        // Hosts read the LEADING code (`bfiErrors.ts`): base missing is answered as this
        // Display, never under an `adapter_refused:` prefix.
        let missing = LoraError::BaseMissing("tenant/b1".into());
        assert_eq!(missing.to_string(), "adapter_base_missing: tenant/b1");
    }

    #[test]
    fn regression_tuple_variants_render_prefix_constant_colon_payload() {
        // thiserror 2 rejects `{}` mixed with `{0}`; the named `code` arg must keep the
        // rendered message byte-for-byte: constant + ": " + payload.
        assert_eq!(
            LoraError::ConfigInvalid("not an object".into()).to_string(),
            format!("{ADAPTER_CONFIG_INVALID}: not an object")
        );
        assert_eq!(
            LoraError::BaseMissing("tenant/b1".into()).to_string(),
            format!("{ADAPTER_BASE_MISSING}: tenant/b1")
        );
        assert_eq!(LoraError::ConfigInvalid("x".into()).to_string(), "adapter_config_invalid: x");
        assert_eq!(LoraError::BaseMissing("org/repo".into()).to_string(), "adapter_base_missing: org/repo");
    }

    #[test]
    fn regression_a_refusal_is_found_anywhere_in_the_chain() {
        let e = anyhow::Error::from(LoraError::Io("gone".into())).context("load m.gguf").context("serve");
        assert_eq!(LoraError::in_chain(&e), Some(&LoraError::Io("gone".into())));
        assert_eq!(LoraError::in_chain(&anyhow::anyhow!("not an adapter")), None);
    }
}
