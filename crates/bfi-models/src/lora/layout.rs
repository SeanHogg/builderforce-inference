//! An adapter's deltas are to the Hugging Face matrices it was trained on; a GGUF converter
//! may store those with rows or columns in another order, or several in one tensor. What it
//! does is REGISTRY DATA here, after llama.cpp's converter (`conversion/llama.py`,
//! `conversion/qwen.py`); [`LoraAdapter::stored_in`] turns an adapter into the base's form.

use std::borrow::Cow;
use std::collections::BTreeMap;

use bfi_gguf::{MetaValue, ModelHeader, TensorInfo};

use super::{base_in_out, LoraAdapter, LoraError, LoraPair};
use crate::arch::architecture_for;

/// A tensor the converter reorders.
struct Reordered {
    arch: &'static str,
    /// The tensor's stem in `blk.{i}.`.
    gguf: &'static str,
    side: Side,
    order: Order,
}

enum Side {
    /// `lora_B`'s rows are the matrix's.
    Rows,
    /// `lora_A`'s columns are.
    Columns,
}

enum Order {
    /// LLaMA's RoPE turns `(i, i + d/2)` of a head, ggml's `(2i, 2i + 1)`. The key counts the
    /// heads (`attention.head_count` where the header has no such key).
    RotaryPairs { heads: &'static str },
    /// The V heads, at the end: Hugging Face keeps those of one K head together, ggml every
    /// first one of each K head, then every second. The key gives a head's width (none: 1).
    VHeads { width: Option<&'static str> },
}

const V_ROWS: Order = Order::VHeads { width: Some("ssm.state_size") };

static REORDERED: &[Reordered] = &[
    Reordered { arch: "llama", gguf: "attn_q", side: Side::Rows, order: Order::RotaryPairs { heads: "attention.head_count" } },
    Reordered { arch: "llama", gguf: "attn_k", side: Side::Rows, order: Order::RotaryPairs { heads: "attention.head_count_kv" } },
    Reordered { arch: "qwen35", gguf: "attn_qkv", side: Side::Rows, order: V_ROWS },
    Reordered { arch: "qwen35", gguf: "attn_gate", side: Side::Rows, order: V_ROWS },
    Reordered { arch: "qwen35", gguf: "ssm_beta", side: Side::Rows, order: Order::VHeads { width: None } },
    Reordered { arch: "qwen35", gguf: "ssm_alpha", side: Side::Rows, order: Order::VHeads { width: None } },
    Reordered { arch: "qwen35", gguf: "ssm_out", side: Side::Columns, order: V_ROWS },
];

impl Reordered {
    /// For each of the `len` stored rows (or columns) the one the adapter has there, or
    /// `None` when the order is the same, or the header's heads do not fit `len` (which the
    /// check of the shapes then refuses).
    fn sources(&self, h: &ModelHeader, len: usize) -> Option<Vec<usize>> {
        let get = |field: &str| {
            let value = h.get(&format!("{}.{field}", self.arch)).and_then(MetaValue::as_u64)?;
            usize::try_from(value).ok().filter(|v| *v > 0)
        };
        // Each group's `x` rows of `y` blocks become `y` rows of `x`.
        let [groups, x, y, width] = match self.order {
            Order::RotaryPairs { heads } => {
                let heads = get(heads).or_else(|| get("attention.head_count"))?;
                [heads, 2, len / heads / 2, 1]
            }
            Order::VHeads { width } => {
                let (k_heads, v_heads) = (get("ssm.group_count")?, get("ssm.time_step_rank")?);
                [1, k_heads, v_heads / k_heads, width.map_or(Some(1), get)?]
            }
        };
        // No `y`: more heads than `len` has rows for.
        if x == 1 || y <= 1 {
            return None;
        }
        let ordered = [groups, x, y].iter().try_fold(width, |n, d| n.checked_mul(*d))?;
        let start = len.checked_sub(ordered)?;
        let mut from: Vec<usize> = (0..start).collect();
        for group in 0..groups {
            for j in 0..y {
                for i in 0..x {
                    let at = start + ((group * x + i) * y + j) * width;
                    from.extend(at..at + width);
                }
            }
        }
        Some(from)
    }

    fn apply(&self, h: &ModelHeader, pair: &mut LoraPair) {
        match self.side {
            Side::Rows => {
                if let Some(from) = self.sources(h, pair.n_out) {
                    pair.b = from.iter().flat_map(|&row| &pair.b[row * pair.rank..(row + 1) * pair.rank]).copied().collect();
                }
            }
            Side::Columns => {
                if let Some(from) = self.sources(h, pair.n_in) {
                    pair.a = pair.a.chunks_exact(pair.n_in).flat_map(|row| from.iter().map(move |&i| row[i])).collect();
                }
            }
        }
    }
}

/// A weight that is some of the rows of a tensor.
struct Part<'h> {
    holder: &'h TensorInfo,
    first: usize,
    rows: usize,
}

/// The weights `h` has only as rows of a tensor its loader cuts, by name
/// ([`crate::Architecture::fused_tensors`]). A header the loader refuses has none: every load
/// reads the header before it looks at the adapter, and has given that error.
fn parts(h: &ModelHeader) -> BTreeMap<String, Part<'_>> {
    let arch = h.architecture().and_then(architecture_for);
    let mut found = BTreeMap::new();
    for fused in arch.and_then(|a| a.fused_tensors(h).ok()).unwrap_or_default() {
        let Ok(holder) = h.tensor(&format!("blk.{}.{}", fused.layer, fused.name)) else { continue };
        if fused.parts.iter().map(|(_, rows)| rows).sum::<usize>() != base_in_out(&holder.dims).1 {
            continue;
        }
        let mut first = 0;
        for (part, rows) in fused.parts {
            let name = format!("blk.{}.{part}", fused.layer);
            if h.tensor(&name).is_err() {
                found.insert(name, Part { holder, first, rows });
            }
            first += rows;
        }
    }
    found
}

/// The tensors of `h` that hold `targets`, alone or among others, each once.
pub(super) fn holders<'h, 't>(h: &'h ModelHeader, targets: impl Iterator<Item = &'t str>) -> Vec<&'h TensorInfo> {
    let parts = parts(h);
    let of = |t: &str| h.tensor(t).ok().or_else(|| parts.get(t).map(|part| part.holder));
    targets.filter_map(of).map(|info| (&info.name, info)).collect::<BTreeMap<_, _>>().into_values().collect()
}

impl LoraPair {
    /// This delta as one to a matrix of `rows` rows, of which these start at `first`.
    fn among(mut self, rows: usize, first: usize) -> Self {
        let mut b = vec![0.0; rows * self.rank];
        b[first * self.rank..][..self.b.len()].copy_from_slice(&self.b);
        (self.b, self.n_out) = (b, rows);
        self
    }

    /// The sum of two deltas to one matrix.
    fn plus(self, other: Self) -> Self {
        let rows = self.b.chunks_exact(self.rank).zip(other.b.chunks_exact(other.rank));
        let b = rows.flat_map(|(x, y)| x.iter().chain(y)).copied().collect();
        Self { rank: self.rank + other.rank, b, a: [self.a, other.a].concat(), ..self }
    }
}

impl LoraAdapter {
    /// This adapter as deltas to `header`'s tensors, everything that can be checked before a
    /// weight byte is placed checked ([`Self::check_base`]). What every loader merges.
    pub fn stored_in(&self, header: &ModelHeader) -> Result<Cow<'_, Self>, LoraError> {
        self.check_architecture(header)?;
        let arch = header.architecture().unwrap_or("");
        let reordered = |tensor: &str| {
            let (_, stem) = tensor.strip_suffix(".weight")?.rsplit_once('.')?;
            REORDERED.iter().find(|r| r.arch == arch && r.gguf == stem)
        };
        let parts = parts(header);
        if self.pairs.keys().all(|t| reordered(t).is_none() && !parts.contains_key(t)) {
            self.check_base(header)?;
            return Ok(Cow::Borrowed(self));
        }
        let mut pairs: BTreeMap<String, (String, LoraPair)> = BTreeMap::new();
        for (tensor, (key, pair)) in &self.pairs {
            let mut pair = pair.clone();
            if let Some(r) = reordered(tensor) {
                r.apply(header, &mut pair);
            }
            let Some(part) = parts.get(tensor) else {
                pairs.insert(tensor.clone(), (key.clone(), pair));
                continue;
            };
            let whole = &part.holder.name;
            if let Some((other, _)) = self.pairs.get(whole) {
                return Err(LoraError::Malformed(format!("{key} and {other} both change {whole}")));
            }
            let (n_in, rows) = base_in_out(&part.holder.dims);
            if (pair.n_in, pair.n_out) != (n_in, part.rows) {
                return Err(super::shape_mismatch(tensor, &pair, (n_in, part.rows)));
            }
            let pair = pair.among(rows, part.first);
            let joined = match pairs.remove(whole) {
                Some((first_key, held)) => (first_key, held.plus(pair)),
                None => (key.clone(), pair),
            };
            pairs.insert(whole.clone(), joined);
        }
        let stored = Self { config: self.config.clone(), pairs, architecture: self.architecture.clone() };
        stored.check_base(header)?;
        Ok(Cow::Owned(stored))
    }
}

#[cfg(test)]
#[path = "layout_tests.rs"]
mod tests;
