//! LoRA adapters applied at load (own-model spec §5 "bfi (Rust)").
//!
//! A PEFT adapter (`adapter_config.json` + `adapter_model.safetensors`) is merged into its
//! base as the base's tensors are placed: for every target, `W += scale · (B @ A)` with
//! `scale = lora_alpha / r` (`/ sqrt(r)` with rsLoRA). Every loader shares the one merge,
//! `crate::weights::merged_values`: the file loaders (every family, the native engine)
//! and the CPU streaming one (`bfi-engine`, hence bfi-node / bfi-web) upload its f32
//! result, and the WebGPU streaming one uploads it as F16 ([`StreamMerge::resident`]).
//!
//! **Memory.** A merged target cannot stay packed: it is dequantized, merged and kept as
//! f32 (4 bytes a weight). On a 1-bit `Q1_0` base a merged matrix is ~28x its packed size,
//! on `Q8_0` ~3.8x; [`LoraAdapter::extra_bytes`] reports the total for a base, so a host
//! can plan for it. A target whose `B @ A` is exactly zero is not merged and stays packed.

mod config;
mod error;
mod layout;
mod merge;
mod names;
mod safetensors;
mod stream;

use std::collections::BTreeMap;

use bfi_core::Tensor;
use bfi_gguf::ModelHeader;

use crate::tutil;
use crate::weight_memory::{held_bytes, weight_memory};

pub use config::LoraConfig;
pub use error::{LoraError, ADAPTER_ARCHITECTURE_MISMATCH, ADAPTER_BASE_MISSING, ADAPTER_CONFIG_INVALID, ADAPTER_REFUSED};
pub use merge::LoraPair;
pub use names::{module_row, parse_key, Half, ModuleRow, TargetKey, LORA_ARCHITECTURES, MODULE_TABLE};
pub use safetensors::{read_tensors, write_f32_tensors, StTensor};
pub use stream::{MergedType, StreamMerge};

/// The file names of a PEFT adapter directory.
pub const ADAPTER_CONFIG_FILE: &str = "adapter_config.json";
pub const ADAPTER_WEIGHTS_FILE: &str = "adapter_model.safetensors";

/// One adapter, ready to merge: its config and a low-rank pair per bfi tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapter {
    config: LoraConfig,
    /// bfi tensor name → (the PEFT `lora_A` key, for errors; the pair).
    pairs: BTreeMap<String, (String, LoraPair)>,
    /// The base architecture the adapter was trained for, when a manifest says so.
    architecture: Option<String>,
}

impl LoraAdapter {
    /// From a parsed config and the `adapter_model.safetensors` bytes.
    pub fn from_parts(config: LoraConfig, safetensors: &[u8]) -> Result<Self, LoraError> {
        let mut halves: BTreeMap<String, [Option<(String, StTensor)>; 2]> = BTreeMap::new();
        for (key, tensor) in read_tensors(safetensors)? {
            let target = parse_key(&key)?;
            let slot = &mut halves.entry(target.tensor.clone()).or_default()[target.half as usize];
            if slot.is_some() {
                return Err(LoraError::Malformed(format!("two {:?} halves for {}", target.half, target.tensor)));
            }
            *slot = Some((key, tensor));
        }
        if halves.is_empty() {
            return Err(LoraError::Malformed("adapter_model.safetensors has no lora_A / lora_B weights".into()));
        }
        let mut pairs = BTreeMap::new();
        for (tensor, [a, b]) in halves {
            let missing = |half: &str| LoraError::Malformed(format!("{tensor}: no {half} beside its other half"));
            let (a_key, a) = a.ok_or_else(|| missing("lora_A"))?;
            let (b_key, b) = b.ok_or_else(|| missing("lora_B"))?;
            let pair = pair_of(config.r, (&a_key, a), (&b_key, b))?;
            pairs.insert(tensor, (a_key, pair));
        }
        Ok(Self { config, pairs, architecture: None })
    }

    /// `adapter_config.json` bytes + `adapter_model.safetensors` bytes.
    pub fn from_bytes(config_json: &[u8], safetensors: &[u8]) -> Result<Self, LoraError> {
        Self::from_parts(LoraConfig::from_json_bytes(config_json)?, safetensors)
    }

    /// A PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`).
    /// (A browser has no filesystem; its host streams the bytes to [`Self::from_parts`].)
    pub fn from_dir(dir: &std::path::Path) -> Result<Self, LoraError> {
        Self::from_files(dir, ADAPTER_WEIGHTS_FILE)
    }

    /// The adapter in `dir` whose weights are the file `weights` there, beside its
    /// `adapter_config.json`: THE one read of an adapter from disk. The caller vouches for
    /// `weights` being a file name of `dir`.
    pub fn from_files(dir: &std::path::Path, weights: &str) -> Result<Self, LoraError> {
        let read = |name: &str| {
            let path = dir.join(name);
            std::fs::read(&path).map_err(|e| LoraError::Io(format!("read {}: {e}", path.display())))
        };
        Self::from_bytes(&read(ADAPTER_CONFIG_FILE)?, &read(weights)?)
    }

    /// Require the base to be `architecture` (a manifest's `architecture`).
    pub fn with_architecture(mut self, architecture: impl Into<String>) -> Self {
        self.architecture = Some(architecture.into());
        self
    }

    /// This adapter with every `lora_A` (`[r, n_in]`) replaced by `f(tensor, A)`, a matrix
    /// of the same shape.
    pub(crate) fn with_inputs(&self, f: impl Fn(&str, Tensor) -> anyhow::Result<Tensor>) -> anyhow::Result<Self> {
        let mut adapter = self.clone();
        for (tensor, (_, pair)) in &mut adapter.pairs {
            let a = tutil::f32_tensor(vec![pair.rank, pair.n_in], std::mem::take(&mut pair.a));
            pair.a = tutil::as_f32(&f(tensor, a)?)?.to_vec();
        }
        Ok(adapter)
    }

    pub fn config(&self) -> &LoraConfig {
        &self.config
    }

    pub fn scale(&self) -> f32 {
        self.config.scale()
    }

    /// The bfi tensors the adapter changes, in name order.
    pub fn targets(&self) -> impl Iterator<Item = &str> {
        self.pairs.keys().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Everything that can be checked before a weight byte is placed: the base's
    /// architecture takes adapters (and is the one the adapter names), and every target is
    /// a tensor of the base with the adapter's `[out, in]`. A base may hold a target in
    /// another form: [`Self::stored_in`] is what a loader calls.
    pub fn check_base(&self, header: &ModelHeader) -> Result<(), LoraError> {
        self.check_architecture(header)?;
        for (tensor, (key, pair)) in &self.pairs {
            let info = header
                .tensor(tensor)
                .map_err(|_| LoraError::MissingTensor { tensor: tensor.clone(), key: key.clone() })?;
            check_shape(tensor, pair, &info.dims)?;
        }
        Ok(())
    }

    fn check_architecture(&self, header: &ModelHeader) -> Result<(), LoraError> {
        let base = header.architecture().unwrap_or("");
        if !LORA_ARCHITECTURES.contains(&base) {
            return Err(LoraError::UnsupportedArchitecture {
                base: base.to_string(),
                supported: LORA_ARCHITECTURES.join(", "),
            });
        }
        if let Some(want) = self.architecture.as_deref().filter(|want| *want != base) {
            return Err(LoraError::ArchitectureMismatch { adapter: want.to_string(), base: base.to_string() });
        }
        Ok(())
    }

    /// Extra host bytes the merged targets take over `header`'s tensors as they are held packed
    /// (a target is held f32): on top of [`crate::weight_memory()`].
    pub fn extra_bytes(&self, header: &ModelHeader) -> u64 {
        self.extra_bytes_as(header, 4)
    }

    /// The adapter's own tensors as they are held while it merges (its pairs, f32): the merge
    /// peak keeps the whole adapter beside the base it streams into, so a load's admission and a
    /// fit's plan count it on top of [`extra_bytes`](Self::extra_bytes)' growth.
    pub fn held_bytes(&self) -> u64 {
        self.pairs.values().map(|(_, pair)| (pair.a.len() + pair.b.len()) as u64 * 4).sum()
    }

    /// Extra bytes the merged targets take over `header`'s packed tensors when each merged
    /// weight is `bytes_per_weight` bytes (4 on the CPU, 2 for an F16 GPU upload).
    pub fn extra_bytes_as(&self, header: &ModelHeader, bytes_per_weight: u64) -> u64 {
        layout::holders(header, self.merged().map(|(tensor, _)| tensor))
            .into_iter()
            .filter_map(|info| {
                let packed = held_bytes(info).ok()?;
                Some((info.n_elems() * bytes_per_weight).saturating_sub(packed))
            })
            .sum()
    }

    /// The largest merged target at `bytes_per_weight`: its name and bytes (one GPU buffer
    /// each, so it must fit the device's buffer limit). `None` when nothing is merged.
    pub fn largest_merged(&self, bytes_per_weight: u64) -> Option<(&str, u64)> {
        self.merged().map(|(tensor, pair)| (tensor, pair.merged_bytes(bytes_per_weight))).max_by_key(|(_, bytes)| *bytes)
    }

    /// Every merged target, uploaded as `ty`, fits one buffer of a device whose largest is
    /// `max_buffer_bytes`.
    pub fn check_merged_fits(&self, header: &ModelHeader, ty: MergedType, max_buffer_bytes: u64) -> Result<(), LoraError> {
        match self.largest_merged(ty.bytes_per_weight()) {
            Some((tensor, bytes)) if bytes > max_buffer_bytes => Err(LoraError::MergedTooLarge {
                tensor: tensor.to_string(),
                bytes,
                ty,
                limit: max_buffer_bytes,
                weights: weight_memory(header).unwrap_or(0) + self.extra_bytes_as(header, ty.bytes_per_weight()),
            }),
            _ => Ok(()),
        }
    }

    /// The targets that are merged (a pair whose `B @ A` is exactly zero is not).
    fn merged(&self) -> impl Iterator<Item = (&str, &LoraPair)> {
        self.pairs.iter().filter(|(_, (_, pair))| !pair.is_zero()).map(|(tensor, (_, pair))| (tensor.as_str(), pair))
    }

    /// The pair that changes tensor `name`, when it is not exactly zero. Its shape was
    /// checked once, by [`Self::stored_in`], which every loader runs before a weight is
    /// placed (`load_model_with`, [`StreamMerge::new`]).
    pub(crate) fn delta_for(&self, name: &str) -> Option<&LoraPair> {
        self.pairs.get(name).map(|(_, pair)| pair).filter(|pair| !pair.is_zero())
    }
}

/// `lora_A` `[r, in]` and `lora_B` `[out, r]`, each rank equal to `r`.
fn pair_of(r: usize, (a_key, a): (&str, StTensor), (b_key, b): (&str, StTensor)) -> Result<LoraPair, LoraError> {
    let dims2 = |key: &str, t: &StTensor| match t.shape.as_slice() {
        &[rows, cols] => Ok((rows, cols)),
        other => Err(LoraError::Malformed(format!("{key} is {other:?}, not a matrix"))),
    };
    let (a_rank, n_in) = dims2(a_key, &a)?;
    let (n_out, b_rank) = dims2(b_key, &b)?;
    if a_rank != r {
        return Err(LoraError::RankMismatch { key: a_key.to_string(), expected: r, got: a_rank });
    }
    if b_rank != r {
        return Err(LoraError::RankMismatch { key: b_key.to_string(), expected: r, got: b_rank });
    }
    Ok(LoraPair { rank: r, n_in, n_out, a: a.data, b: b.data })
}

/// The GGUF `dims` (innermost first) as `(n_in, n_out)`, leading dims folded into `n_out`.
fn base_in_out(dims: &[u64]) -> (usize, usize) {
    let base_in = dims.first().copied().unwrap_or(0) as usize;
    let base_out = dims.iter().skip(1).product::<u64>() as usize;
    (base_in, base_out)
}

/// The GGUF `dims` (innermost first: `[n_in, n_out]`, `[n_in]` for one row) against the pair's `[n_out, n_in]`.
fn check_shape(tensor: &str, pair: &LoraPair, dims: &[u64]) -> Result<(), LoraError> {
    let (base_in, base_out) = base_in_out(dims);
    if base_in != pair.n_in || base_out != pair.n_out {
        return Err(shape_mismatch(tensor, pair, (base_in, base_out)));
    }
    Ok(())
}

fn shape_mismatch(tensor: &str, pair: &LoraPair, (base_in, base_out): (usize, usize)) -> LoraError {
    LoraError::ShapeMismatch { tensor: tensor.to_string(), base_out, base_in, adapter_out: pair.n_out, adapter_in: pair.n_in }
}

#[cfg(test)]
mod dir_tests;
#[cfg(test)]
mod tests;
