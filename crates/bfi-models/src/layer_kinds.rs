//! Which layers of a model are recurrent (gated-delta / linear attention) and which are
//! full attention: the one reading of the header, used by the `qwen35` load. A memory plan asks
//! that load what it keeps ([`crate::sequence_shape`]). In order:
//!
//! 1. `{arch}.attention.recurrent_layers`, a bool per layer, true for recurrent (what a
//!    converter writes, if anything);
//! 2. `{arch}.attention.layer_types`: a string names its kind (`full_attention`,
//!    `linear_attention`, …); an integer is `0` for full attention, else recurrent;
//! 3. `{arch}.full_attention_interval` = `n` (qwen35): full attention every `n`th layer;
//! 4. the architecture's default: `qwen35`'s 3+1 hybrid, all full attention for every
//!    other architecture.
//!
//! A missing key or an unreadable entry falls through to the next. The MTP blocks after
//! the trunk ([`trunk_layers`]) are never recurrent.

use anyhow::ensure;
use bfi_gguf::{MetaValue, ModelHeader};

use crate::family::registry::{DEEPSEEK2_FAMILY, GLM4MOE_FAMILY};
use crate::qwen35;

/// `true` per layer that is recurrent, `false` per full-attention layer.
pub fn recurrent_layers(h: &ModelHeader, arch: &str, n_layer: usize) -> Vec<bool> {
    let entries = |field: &str| match h.get(&format!("{arch}.attention.{field}")) {
        Some(MetaValue::Array(items)) => items.as_slice(),
        _ => &[],
    };
    let (flags, kinds) = (entries("recurrent_layers"), entries("layer_types"));
    let interval = h.get(&format!("{arch}.full_attention_interval")).and_then(MetaValue::as_u64);
    let interval = interval.filter(|&n| n > 0 && arch == qwen35::ARCH_NAME);
    let trunk = trunk_layers(h, arch);
    let of = |list: &[MetaValue], i: usize| list.get(i).and_then(is_recurrent_kind);
    (0..n_layer)
        .map(|i| {
            i < trunk
                && of(flags, i).or_else(|| of(kinds, i)).unwrap_or_else(|| match interval {
                    Some(n) => !(i as u64 + 1).is_multiple_of(n),
                    None => default_is_recurrent(arch, i),
                })
        })
        .collect()
}

/// The architectures whose `block_count` includes MTP blocks.
const COUNT_MTP_BLOCKS: [&str; 3] = [qwen35::ARCH_NAME, GLM4MOE_FAMILY.name, DEEPSEEK2_FAMILY.name];

/// The blocks a forward pass runs: `{arch}.block_count`, for [`COUNT_MTP_BLOCKS`] without the
/// MTP (`{arch}.nextn_predict_layers`) blocks at the end. No other architecture's loader reads
/// that key: it runs every block.
pub fn trunk_layers(h: &ModelHeader, arch: &str) -> usize {
    let get = |field: &str| h.get(&format!("{arch}.{field}")).and_then(MetaValue::as_u64);
    let blocks = get("block_count").unwrap_or(u64::MAX);
    let mtp = get("nextn_predict_layers").filter(|_| COUNT_MTP_BLOCKS.contains(&arch)).unwrap_or(0);
    usize::try_from(blocks.saturating_sub(mtp)).unwrap_or(usize::MAX)
}

/// How many of a header's `n_block` blocks a load of it runs ([`trunk_layers`]), refusing a
/// file of MTP blocks alone.
pub(crate) fn run_layers(h: &ModelHeader, arch: &str, n_block: usize) -> anyhow::Result<usize> {
    let n_layer = trunk_layers(h, arch).min(n_block);
    ensure!(n_layer > 0, "{arch}: every block is an MTP block, there is nothing to run");
    Ok(n_layer)
}

/// Whether tensor `name` belongs to an MTP block of a model that runs `n_layer` blocks.
pub(crate) fn is_mtp_name(name: &str, n_layer: usize) -> bool {
    if name.starts_with("mtp.") || name.starts_with("nextn.") {
        return true;
    }
    let block = name.strip_prefix("blk.").and_then(|rest| rest.split_once('.'));
    block.and_then(|(index, _)| index.parse::<usize>().ok()).is_some_and(|i| i >= n_layer)
}

/// The kind one entry names, `None` when it names none.
fn is_recurrent_kind(entry: &MetaValue) -> Option<bool> {
    match entry.as_str() {
        Some(s) if is_full_kind(s) => Some(false),
        Some(s) => is_linear_kind(s).then_some(true),
        None => entry.as_u64().map(|v| v != 0),
    }
}

/// The layer kind without a `layer_types` entry: `qwen35`'s 3+1 hybrid, else full.
pub fn default_is_recurrent(arch: &str, il: usize) -> bool {
    arch == qwen35::ARCH_NAME && qwen35::default_is_recurrent(il)
}

fn is_linear_kind(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "linear_attention" | "recurrent" | "gated_delta" | "delta_net" | "ssm" | "linear"
    )
}

fn is_full_kind(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "full_attention" | "attention" | "full" | "mha" | "softmax"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(arch: &str, keys: &[(&str, MetaValue)]) -> ModelHeader {
        let meta = keys.iter().map(|(k, v)| (format!("{arch}.{k}"), v.clone())).collect();
        ModelHeader::from_bytes(&bfi_gguf::writer::write_gguf(&meta, &[]).unwrap()).unwrap()
    }

    fn kinds(arch: &str, n_layer: usize, keys: &[(&str, MetaValue)]) -> Vec<bool> {
        recurrent_layers(&header(arch, keys), arch, n_layer)
    }

    #[test]
    fn regression_a_converted_headers_layer_kinds_are_read() {
        // regression: only `layer_types`, which no converter writes, was read, so another
        // interval or an explicit list loaded the wrong kind of layer.
        let list = |v: &[bool]| MetaValue::Array(v.iter().map(|&b| MetaValue::Bool(b)).collect());
        let interval = ("full_attention_interval", MetaValue::U32(2));
        assert_eq!(kinds("qwen35", 4, std::slice::from_ref(&interval)), [true, false, true, false]);
        assert_eq!(kinds("qwen3", 4, std::slice::from_ref(&interval)), [false; 4], "another architecture's default");
        let flags = ("attention.recurrent_layers", list(&[false, true, true]));
        assert_eq!(kinds("qwen35", 4, &[flags, interval]), [false, true, true, false], "the list first, then the interval");
        assert_eq!(kinds("qwen35", 4, &[("full_attention_interval", MetaValue::U32(0))]), [true, true, true, false]);
    }

    #[test]
    fn regression_the_mtp_blocks_a_header_counts_are_not_recurrent() {
        let keys = [("block_count", MetaValue::U32(5)), ("nextn_predict_layers", MetaValue::U32(1))];
        assert_eq!(kinds("qwen35", 5, &keys), [true, true, true, false, false]);
    }

    #[test]
    fn glm4moe_runs_its_blocks_without_the_mtp_ones_and_needs_one() {
        let of = |mtp| header("glm4moe", &[("block_count", MetaValue::U32(5)), ("nextn_predict_layers", MetaValue::U32(mtp))]);
        assert_eq!(run_layers(&of(1), "glm4moe", 5).unwrap(), 4);
        assert_eq!(run_layers(&of(0), "glm4moe", 5).unwrap(), 5);
        let err = run_layers(&of(5), "glm4moe", 5).unwrap_err().to_string();
        assert_eq!(err, "glm4moe: every block is an MTP block, there is nothing to run");
    }

    #[test]
    fn regression_only_qwen35_counts_mtp_blocks_apart() {
        // regression: taken off every architecture's blocks, though only qwen35's load does.
        let keys = [("block_count", MetaValue::U32(5)), ("nextn_predict_layers", MetaValue::U32(1))];
        let trunk = |arch| trunk_layers(&header(arch, &keys), arch);
        assert_eq!((trunk("qwen35"), trunk("qwen3"), trunk("llama")), (4, 5, 5));
    }
}
