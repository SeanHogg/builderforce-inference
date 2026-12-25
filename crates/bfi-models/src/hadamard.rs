//! Hadamard-folded weights (`prism.hadamard.*`), after llama.cpp's `load_hparams_hadamard`
//! and `build_hadamard_input`.
//!
//! A folded matrix is stored as `W·D·H`: `D` a diagonal of ±1 signs, `H` the normalized
//! Walsh-Hadamard transform of every `block` of inputs. Both undo themselves, so
//! `W·x = (W·D·H)·(H·D·x)`: the weight keeps its file bytes and its INPUT is signed, then
//! transformed ([`Fold::apply`]). A folded embedding table stores `H·D·row`, so a looked-up
//! row is transformed, then signed ([`Fold::undo`]).
//!
//! Without the transform such a file loads and answers nonsense, so the contract is read
//! whole or refused, and [`check_architecture`] refuses it for every architecture whose
//! forward pass does not apply it.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Context};
use bfi_core::{Backend, Tensor};
use bfi_gguf::{MetaValue, ModelHeader};

use crate::lora::LoraAdapter;
use crate::{qwen35, tutil};

const PREFIX: &str = "prism.hadamard.";
/// Every key of the contract; another one could change what the weights mean.
const KEYS: &[&str] = &[
    "version", "tied_output", "block_size", "transform", "axis", "sign_mode", "sign_widths",
    "sign_values", "weight_names", "inverse_weight_names", "gdn_v_grouped",
];
/// Architectures whose forward pass applies the transform.
const ARCHITECTURES: &[&str] = &[qwen35::ARCH_NAME];
/// The `blk.N.{}.weight` matrices whose input those forward passes transform.
const FOLDABLE: &[&str] = &[
    "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_qkv_gate", "attn_output",
    "ffn_gate", "ffn_up", "ffn_down", "ssm_out",
];
const EMBEDDING: &str = "token_embd.weight";
const OUTPUT: &str = "output.weight";

fn is_folded(h: &ModelHeader) -> bool {
    h.metadata.keys().any(|k| k.starts_with(PREFIX))
}

/// Refuse a folded file for an architecture that would run its weights as plain ones. Every
/// loader (file, streamed, GPU-resident) passes here with its config.
pub(crate) fn check_architecture(h: &ModelHeader, arch: &str) -> anyhow::Result<()> {
    ensure!(
        !is_folded(h) || ARCHITECTURES.contains(&arch),
        "{arch}: Hadamard-folded weights ({PREFIX}*) are not supported on this architecture (only {ARCHITECTURES:?})"
    );
    Ok(())
}

/// The value order of `ssm_out`'s input in a `gdn_v_grouped` file: the V heads of one K head
/// side by side, where the layer has head `h` on K head `h % k_heads`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VHeads {
    pub(crate) k_heads: usize,
    pub(crate) v_heads: usize,
    pub(crate) head_dim: usize,
}

impl VHeads {
    /// `rows` (each `v_heads × head_dim` wide) with their heads in the grouped order.
    fn grouped(&self, rows: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows.chunks_exact(self.v_heads * self.head_dim) {
            for head in (0..self.k_heads).flat_map(|k| (k..self.v_heads).step_by(self.k_heads)) {
                out.extend_from_slice(&row[head * self.head_dim..(head + 1) * self.head_dim]);
            }
        }
        out
    }
}

/// How one folded weight's input is transformed.
#[derive(Clone, Debug)]
pub(crate) struct Fold {
    block: usize,
    /// A ±1 per input; `None` for all ones.
    signs: Option<Arc<[f32]>>,
    grouping: Option<VHeads>,
}

impl Fold {
    /// The rows `x` as the folded weight reads them.
    pub(crate) fn apply(&self, b: &dyn Backend, x: &Tensor) -> anyhow::Result<Tensor> {
        let data = tutil::as_f32(x)?;
        let data = self.grouping.map_or_else(|| data.to_vec(), |heads| heads.grouped(data));
        self.transform(b, tutil::f32_tensor(x.shape.clone(), data))
    }

    /// [`Self::apply`] in `x`'s own memory, unless its heads have to be regrouped.
    fn apply_owned(&self, b: &dyn Backend, x: Tensor) -> anyhow::Result<Tensor> {
        match self.grouping {
            None => self.transform(b, x),
            Some(_) => self.apply(b, &x),
        }
    }

    fn transform(&self, b: &dyn Backend, mut x: Tensor) -> anyhow::Result<Tensor> {
        b.hadamard(&mut x, self.block, self.signs.as_deref(), false)?;
        Ok(x)
    }

    /// The rows looked up in a folded table, back as the model's own.
    pub(crate) fn undo(&self, b: &dyn Backend, x: &mut Tensor) -> anyhow::Result<()> {
        b.hadamard(x, self.block, self.signs.as_deref(), true)
    }
}

/// `x` as a weight with this `fold` reads it: itself without one.
pub(crate) fn folded<'a>(fold: &Option<Fold>, b: &dyn Backend, x: &'a Tensor) -> anyhow::Result<Cow<'a, Tensor>> {
    fold.as_ref().map_or(Ok(Cow::Borrowed(x)), |fold| fold.apply(b, x).map(Cow::Owned))
}

/// [`folded`] of rows the caller is done with.
pub(crate) fn fold_owned(fold: &Option<Fold>, b: &dyn Backend, x: Tensor) -> anyhow::Result<Tensor> {
    match fold {
        Some(fold) => fold.apply_owned(b, x),
        None => Ok(x),
    }
}

/// A file's folding: which weights, and how.
#[derive(Debug)]
pub(crate) struct Folding {
    block: usize,
    /// Per input width; `None` when every sign is +1.
    signs: Option<BTreeMap<usize, Arc<[f32]>>>,
    weights: BTreeSet<String>,
    embedding: bool,
    grouping: Option<VHeads>,
}

impl Folding {
    /// The header's folding, `None` for a plain file. `heads` are the delta layers', if any.
    pub(crate) fn parse(h: &ModelHeader, heads: Option<VHeads>) -> anyhow::Result<Option<Self>> {
        if !is_folded(h) {
            return Ok(None);
        }
        Self::parse_contract(h, heads).context("Hadamard-folded weights").map(Some)
    }

    fn parse_contract(h: &ModelHeader, heads: Option<VHeads>) -> anyhow::Result<Self> {
        if let Some(key) = h.metadata.keys().find(|k| k.strip_prefix(PREFIX).is_some_and(|k| !KEYS.contains(&k))) {
            bail!("unknown key {key}");
        }
        let get = |key: &str| h.get(&format!("{PREFIX}{key}"));
        let require = |key: &str| get(key).ok_or_else(|| anyhow!("missing {PREFIX}{key}"));
        let flag = |key: &str| match get(key) {
            None => Ok(false),
            Some(MetaValue::Bool(set)) => Ok(*set),
            Some(other) => Err(anyhow!("{PREFIX}{key} is not a flag: {other:?}")),
        };
        let names = |key: &str| match get(key) {
            None => Ok(Vec::new()),
            Some(v) => v.as_string_array().ok_or_else(|| anyhow!("{PREFIX}{key} is not a list of names")),
        };

        let version = require("version")?.as_u64();
        ensure!(matches!(version, Some(1 | 2)), "unsupported version {version:?}");
        let (tied, grouped) = (flag("tied_output")?, flag("gdn_v_grouped")?);
        ensure!((version == Some(2)) == tied, "version 2 means tied_output, version 1 forbids it");
        for (key, supported) in [("transform", "normalized-sylvester-walsh-hadamard"), ("axis", "input-last-dimension")] {
            let got = require(key)?.as_str();
            ensure!(got == Some(supported), "unsupported {key} {got:?}");
        }
        let block = require("block_size")?.as_u64().and_then(|b| usize::try_from(b).ok()).unwrap_or(0);
        ensure!(block.is_power_of_two(), "block_size {block} is not a power of two");
        let signs = match require("sign_mode")?.as_str() {
            Some("identity") => None,
            Some("explicit") => Some(sign_vectors(require("sign_widths")?, require("sign_values")?, block)?),
            other => bail!("unsupported sign_mode {other:?}"),
        };

        let mut weights = BTreeSet::new();
        for name in names("weight_names")? {
            ensure!(is_foldable(name), "{name} is not a weight whose input bfi transforms");
            ensure!(weights.insert(name.to_string()), "{name} is listed twice");
        }
        ensure!(!weights.is_empty(), "weight_names is empty");
        let inverse = names("inverse_weight_names")?;
        ensure!(inverse.is_empty() || inverse == [EMBEDDING], "inverse_weight_names {inverse:?} is not [{EMBEDDING}]");
        let embedding = !inverse.is_empty();
        let has_output = h.tensor(OUTPUT).is_ok();
        ensure!(!tied || (embedding && !has_output), "tied_output needs a folded {EMBEDDING} and no {OUTPUT}");
        ensure!(tied || !embedding || has_output, "a folded {EMBEDDING} as the output needs version 2 and tied_output");
        if tied {
            weights.insert(EMBEDDING.to_string());
        }

        let folding = Self { block, signs, weights, embedding, grouping: heads.filter(|_| grouped) };
        for name in &folding.weights {
            let width = h.tensor(name)?.dims.first().copied().unwrap_or(0);
            folding.of(name, usize::try_from(width)?)?;
        }
        Ok(folding)
    }

    /// The fold of the weight `name` over `n_in` inputs, `None` when it is stored plain.
    pub(crate) fn of(&self, name: &str, n_in: usize) -> anyhow::Result<Option<Fold>> {
        if !self.weights.contains(name) {
            return Ok(None);
        }
        let mut fold = self.over(name, n_in)?;
        if name.ends_with(".ssm_out.weight") {
            if let Some(heads) = self.grouping {
                ensure!(heads.v_heads * heads.head_dim == n_in, "{name}: {n_in} inputs for {heads:?}");
                fold.grouping = Some(heads);
            }
        }
        Ok(Some(fold))
    }

    /// The fold of the token embedding's rows, `None` when they are stored plain.
    pub(crate) fn embedding(&self, n_embd: usize) -> anyhow::Result<Option<Fold>> {
        self.embedding.then(|| self.over(EMBEDDING, n_embd)).transpose()
    }

    /// The fold of the output head: `output.weight`, or the token embedding when `tied`.
    pub(crate) fn head(&self, tied: bool, n_embd: usize) -> anyhow::Result<Option<Fold>> {
        self.of(if tied { EMBEDDING } else { OUTPUT }, n_embd)
    }

    fn over(&self, name: &str, width: usize) -> anyhow::Result<Fold> {
        let block = self.block;
        ensure!(width > 0 && width.is_multiple_of(block), "{name}: blocks of {block} over {width} inputs");
        let signs = match &self.signs {
            None => None,
            Some(by_width) => Some(by_width.get(&width).cloned().ok_or_else(|| anyhow!("{name}: no signs for {width} inputs"))?),
        };
        Ok(Fold { block, signs, grouping: None })
    }

    /// `adapter` for these stored weights. Its `B·A` is a delta to the plain `W`; folded like
    /// `W` it is `B·(A·D·H)`, and `D` and `H` are symmetric: each row of `A` is an input.
    pub(crate) fn adapter(&self, b: &dyn Backend, adapter: &LoraAdapter) -> anyhow::Result<LoraAdapter> {
        adapter.with_inputs(|name, a| match self.of(name, a.shape[1])? {
            Some(fold) => fold.apply(b, &a),
            None => Ok(a),
        })
    }
}

/// `output.weight`, or a [`FOLDABLE`] matrix of any block.
fn is_foldable(name: &str) -> bool {
    let in_block = || {
        let (layer, kind) = name.strip_prefix("blk.")?.split_once('.')?;
        layer.parse::<usize>().ok()?;
        kind.strip_suffix(".weight")
    };
    name == OUTPUT || in_block().is_some_and(|kind| FOLDABLE.contains(&kind))
}

/// `sign_values`, cut into one vector per width of `sign_widths`.
fn sign_vectors(widths: &MetaValue, values: &MetaValue, block: usize) -> anyhow::Result<BTreeMap<usize, Arc<[f32]>>> {
    let (MetaValue::Array(widths), MetaValue::Array(values)) = (widths, values) else {
        bail!("sign_widths and sign_values must be lists");
    };
    ensure!(!widths.is_empty(), "sign_mode is explicit but sign_widths is empty");
    let (mut out, mut rest) = (BTreeMap::new(), values.as_slice());
    for width in widths {
        let width = width.as_u64().and_then(|w| usize::try_from(w).ok()).unwrap_or(0);
        ensure!(width > 0 && width.is_multiple_of(block) && width <= rest.len(), "invalid sign width {width}");
        let (these, after) = rest.split_at(width);
        rest = after;
        let signs = these.iter().map(sign).collect::<Option<Arc<[f32]>>>().context("sign_values must be 1 or -1")?;
        ensure!(out.insert(width, signs).is_none(), "sign width {width} is listed twice");
    }
    ensure!(rest.is_empty(), "sign_values has {} values too many", rest.len());
    Ok(out)
}

fn sign(v: &MetaValue) -> Option<f32> {
    let v = match *v {
        MetaValue::I8(v) => i64::from(v),
        MetaValue::I16(v) => i64::from(v),
        MetaValue::I32(v) => i64::from(v),
        MetaValue::I64(v) => v,
        _ => return None,
    };
    matches!(v, 1 | -1).then_some(v as f32)
}

#[cfg(test)]
#[path = "hadamard_tests.rs"]
mod tests;
