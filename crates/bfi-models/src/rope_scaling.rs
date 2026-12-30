//! How a GGUF stretches its trained context: the one reader of the `{arch}.rope.scaling.*`
//! keys. Every architecture's config is parsed through it (`crate::qwen3::config`), so a
//! scaling is run or refused for all of them alike.
//!
//! The keys, their defaults and the magnitude follow llama.cpp b13628 (`load_hparams`, the
//! `llama_context` constructor, `llama_model::get_yarn_attn_factor`); the formula the
//! parameters feed is `bfi_core`'s (`rope.rs`).

use anyhow::{anyhow, bail, ensure};
use bfi_core::RopeParams;
use bfi_gguf::{MetaValue, ModelHeader};

use crate::family::registry::DEEPSEEK2_FAMILY;
use crate::qwen3::MAX_CONTEXT;

/// The keys under `{arch}.rope.scaling.` that are read here.
const TYPE: &str = "type";
const FACTOR: &str = "factor";
const ATTN_FACTOR: &str = "attn_factor";
const ORIGINAL_CONTEXT: &str = "original_context_length";
const EXT_FACTOR: &str = "yarn_ext_factor";
const YARN_ATTN_FACTOR: &str = "yarn_attn_factor";
const BETA_FAST: &str = "yarn_beta_fast";
const BETA_SLOW: &str = "yarn_beta_slow";
/// Whether the weights were tuned with the scaling: it changes no computation.
const FINETUNED: &str = "finetuned";
/// How much of YaRN's magnitude the scores have rather than the rotated values, for
/// [`READ_LOG_MULTIPLIER`].
const LOG_MULTIPLIER: &str = "yarn_log_multiplier";
const KEYS: &[&str] =
    &[TYPE, FACTOR, ATTN_FACTOR, ORIGINAL_CONTEXT, EXT_FACTOR, YARN_ATTN_FACTOR, BETA_FAST, BETA_SLOW, FINETUNED];

/// The architectures whose attention scales its scores by [`log_multiplier`].
const READ_LOG_MULTIPLIER: [&str; 1] = [DEEPSEEK2_FAMILY.name];

/// Whether an unread key's value asks for what is computed anyway: the pairs YaRN blends
/// between are rounded outwards, and there is no NTK alpha and no multiplier of the magnitude.
fn asks_for_nothing(key: &str, value: &MetaValue) -> bool {
    match key {
        "yarn_truncate" => matches!(value, MetaValue::Bool(true)),
        "alpha" | LOG_MULTIPLIER => value.as_f64() == Some(0.0),
        _ => false,
    }
}

/// Tensors that hold a frequency factor per pair (Llama 3.1+; the long-context Phi-3s).
const FACTOR_TENSORS: &[&str] = &["rope_freqs.weight", "rope_factors_long.weight", "rope_factors_short.weight"];

/// A header's RoPE scaling. Its fields go into [`RopeParams`] as they are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RopeScaling {
    pub(crate) freq_scale: f32,
    pub(crate) ext_factor: f32,
    pub(crate) attn_factor: f32,
    pub(crate) beta_fast: f32,
    pub(crate) beta_slow: f32,
    /// The context before the stretch.
    pub(crate) original_ctx: usize,
}

impl RopeScaling {
    /// Read `h`'s scaling under `arch`, whose stretched context is `n_ctx`. A type, key or
    /// tensor that is not implemented is refused, never ignored.
    pub(crate) fn parse(h: &ModelHeader, arch: &str, n_ctx: usize) -> anyhow::Result<Self> {
        for name in FACTOR_TENSORS {
            ensure!(h.tensor(name).is_err(), "{arch}: tensor {name} (RoPE frequency factors) is not supported yet");
        }
        let keys = Keys { h, prefix: format!("{arch}.rope.scaling.") };
        keys.refuse_unread(READ_LOG_MULTIPLIER.contains(&arch))?;

        // Without a type a factor scales linearly.
        let kind = match keys.get(TYPE) {
            None => "linear",
            Some(v) => v.as_str().ok_or_else(|| anyhow!("{}{TYPE}: expected a name, got {v:?}", keys.prefix))?,
        };
        let yarn = match kind {
            "none" | "linear" => false,
            "yarn" => true,
            other => bail!("{arch}: rope scaling '{other}' is not implemented (none / linear / yarn only)"),
        };
        let factor = match keys.number(FACTOR)? {
            Some(f) => Some(f),
            None => finite(h, &format!("{arch}.rope.scale_linear"))?,
        };
        ensure!(factor.is_none_or(|f| f >= 0.0), "{arch}: a rope scaling factor of {factor:?} is not a stretch");
        // A factor of 0 is no factor.
        let factor = factor.filter(|&f| f > 0.0 && kind != "none").unwrap_or(1.0);
        let ext_factor = match keys.number(EXT_FACTOR)? {
            Some(f) if f >= 0.0 => f as f32,
            _ if yarn => 1.0,
            _ => 0.0,
        };
        // The magnitude YaRN itself gives (`RopeParams::magnitude`) replaces the header's
        // `yarn_attn_factor`; `attn_factor` multiplies either.
        let own = keys.number(YARN_ATTN_FACTOR)?.filter(|_| ext_factor == 0.0).unwrap_or(1.0);
        if let Some(v) = keys.get(FINETUNED) {
            ensure!(matches!(v, MetaValue::Bool(_)), "{}{FINETUNED}: expected true or false, got {v:?}", keys.prefix);
        }
        let original_ctx = match keys.get(ORIGINAL_CONTEXT) {
            None => n_ctx,
            Some(v) => match v.as_u64() {
                Some(0) => n_ctx,
                Some(n) if n <= MAX_CONTEXT as u64 => n as usize,
                _ => bail!("{}{ORIGINAL_CONTEXT}: {v:?} is not a context length", keys.prefix),
            },
        };
        // With a log multiplier the scores carry the magnitude ([`Self::score_magnitude`]), so
        // the rotation's own is taken back.
        let in_scores = ext_factor != 0.0 && log_multiplier(h, arch)? != 0.0;
        let own = if in_scores { own / (1.0 + 0.1 * factor.ln()) } else { own };
        let scaling = Self {
            freq_scale: (1.0 / factor) as f32,
            ext_factor,
            attn_factor: (own * keys.number(ATTN_FACTOR)?.unwrap_or(1.0)) as f32,
            beta_fast: keys.number(BETA_FAST)?.unwrap_or(32.0) as f32,
            beta_slow: keys.number(BETA_SLOW)?.unwrap_or(1.0) as f32,
            original_ctx,
        };
        ensure!(
            scaling.freq_scale.is_normal() && scaling.attn_factor > 0.0,
            "{arch}: rope scaling out of range: {scaling:?}"
        );
        if ext_factor != 0.0 {
            ensure!(scaling.beta_fast > 0.0 && scaling.beta_slow > 0.0, "{arch}: YaRN's betas are not over 0: {scaling:?}");
            ensure!(factor >= 1.0, "{arch}: YaRN with a factor of {factor} below 1");
            // The pairs it blends are found by dividing by the base's logarithm.
            for key in ["rope.freq_base", "rope.freq_base_swa"] {
                let base = finite(h, &format!("{arch}.{key}"))?;
                ensure!(base.is_none_or(|b| b > 1.0), "{arch}.{key}: YaRN needs a base over 1, got {base:?}");
            }
        }
        Ok(scaling)
    }

    /// The magnitude of a query and of a key under an attention that reads `log_multiplier`:
    /// its scores are multiplied by the square (llama.cpp's `mscale`, `deepseek2.cpp`).
    pub(crate) fn score_magnitude(self, log_multiplier: f32) -> f32 {
        let stretch = (1.0 / self.freq_scale).ln();
        self.attn_factor * (1.0 + 0.1 * stretch) * (1.0 + 0.1 * log_multiplier * stretch)
    }

    /// The scaling of layers that keep their trained context (gemma3's sliding-window ones).
    pub(crate) fn unstretched(self) -> Self {
        Self { freq_scale: 1.0, ..self }
    }

    /// RoPE over the first `n_rot` dims of `head_dim`-wide heads at `freq_base`.
    pub(crate) fn params(self, freq_base: f32, head_dim: usize, n_rot: usize, neox: bool) -> RopeParams {
        RopeParams {
            n_dims: head_dim,
            n_ctx: self.original_ctx,
            freq_base,
            freq_scale: self.freq_scale,
            ext_factor: self.ext_factor,
            attn_factor: self.attn_factor,
            beta_fast: self.beta_fast,
            beta_slow: self.beta_slow,
            n_rot,
            neox,
        }
    }
}

/// The metadata under one `{arch}.rope.scaling.` prefix.
struct Keys<'a> {
    h: &'a ModelHeader,
    prefix: String,
}

impl Keys<'_> {
    fn get(&self, key: &str) -> Option<&MetaValue> {
        self.h.get(&format!("{}{key}", self.prefix))
    }

    fn number(&self, key: &str) -> anyhow::Result<Option<f64>> {
        finite(self.h, &format!("{}{key}", self.prefix))
    }

    fn refuse_unread(&self, reads_log_multiplier: bool) -> anyhow::Result<()> {
        for (name, value) in &self.h.metadata {
            if let Some(key) = name.strip_prefix(&self.prefix) {
                let read = KEYS.contains(&key) || (key == LOG_MULTIPLIER && reads_log_multiplier);
                ensure!(read || asks_for_nothing(key, value), "{name} = {value:?} is not implemented");
            }
        }
        Ok(())
    }
}

/// `arch`'s multiplier of the logarithm in YaRN's magnitude, 0 without one. The converter
/// writes a tenth of it.
pub(crate) fn log_multiplier(h: &ModelHeader, arch: &str) -> anyhow::Result<f32> {
    let written = finite(h, &format!("{arch}.rope.scaling.{LOG_MULTIPLIER}"))?;
    Ok(written.unwrap_or(0.0) as f32 / 0.1)
}

/// The finite number under `key`; `None` when the header has no such key.
fn finite(h: &ModelHeader, key: &str) -> anyhow::Result<Option<f64>> {
    let Some(v) = h.get(key) else { return Ok(None) };
    let number = v.as_f64().filter(|f| f.is_finite());
    number.map(Some).ok_or_else(|| anyhow!("{key}: expected a finite number, got {v:?}"))
}

#[cfg(test)]
#[path = "rope_scaling_tests.rs"]
pub(crate) mod tests;
