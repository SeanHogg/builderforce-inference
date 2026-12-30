//! The block and head counts a header may ask for: one rule for every loader and for the memory
//! fit (`bfi_runtime::fit`, by [`crate::check_header`]): `qwen3::parse_attention_config` applies it.

use anyhow::ensure;
use bfi_gguf::{MetaValue, ModelHeader};

use crate::layer_kinds::trunk_layers;

/// The most blocks a header may ask for (llama.cpp's `LLAMA_MAX_LAYERS`): the loaders
/// reserve per block before any tensor is found.
const MAX_BLOCKS: u64 = 512;

/// The most values a header's heads may span together: far over any known model, and small
/// enough that the size of a KV cache cannot overflow 64 bits. No tensor's shape bounds a
/// hybrid model without full-attention layers.
const MAX_ATTENTION_WIDTH: u64 = 1 << 20;

/// Refuse counts no loader accepts, before anything is reserved per block. The values are
/// the header's own: `block_count` (MTP blocks included), `attention.head_count`,
/// `attention.head_count_kv` (`head_count` when absent) and `attention.key_length`
/// (`embedding_length / head_count` when absent, 0 when that cannot be computed).
pub(crate) fn check_header_shape(n_block: u64, n_head: u64, n_head_kv: u64, head_dim: u64) -> anyhow::Result<()> {
    ensure!((1..=MAX_BLOCKS).contains(&n_block), "block_count {n_block} is not in 1..={MAX_BLOCKS}");
    ensure!(n_head > 0 && n_head_kv > 0, "head counts must be > 0");
    ensure!(n_head.is_multiple_of(n_head_kv), "GQA: n_head {n_head} % n_head_kv {n_head_kv} != 0");
    ensure!(head_dim > 0, "head_dim must be > 0");
    ensure!(
        n_head.checked_mul(head_dim).is_some_and(|width| width <= MAX_ATTENTION_WIDTH),
        "{n_head} heads of {head_dim} are wider than {MAX_ATTENTION_WIDTH}"
    );
    Ok(())
}

/// A model by its size, for what llama.cpp knows of some models that their headers do not say.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ModelSize {
    /// The blocks a forward pass runs.
    pub(crate) n_layer: usize,
    /// `None` for any vocabulary.
    pub(crate) n_vocab: Option<usize>,
}

impl ModelSize {
    /// Whether `h`, a header of `arch`, is of a model this large. The vocabulary is
    /// `{arch}.vocab_size`, else the length of the tokenizer's list.
    pub(crate) fn is_of(&self, h: &ModelHeader, arch: &str) -> bool {
        let tokens = || match h.get("tokenizer.ggml.tokens") {
            Some(MetaValue::Array(tokens)) => Some(tokens.len()),
            _ => None,
        };
        let n_vocab = || h.arch_u64("vocab_size").map(|n| n as usize).or_else(tokens);
        trunk_layers(h, arch) == self.n_layer && self.n_vocab.is_none_or(|n| n_vocab() == Some(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_is_the_blocks_that_run_and_the_vocabulary_wherever_it_is_said() {
        let header = |keys: &[(&str, MetaValue)]| {
            let mut meta: std::collections::BTreeMap<_, _> = keys.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
            meta.insert("general.architecture".into(), MetaValue::String("glm4moe".into()));
            meta.insert("glm4moe.block_count".into(), MetaValue::U32(5));
            meta.insert("glm4moe.nextn_predict_layers".into(), MetaValue::U32(1));
            ModelHeader::from_bytes(&bfi_gguf::writer::write_gguf(&meta, &[]).unwrap()).unwrap()
        };
        let is = |keys: &[(&str, MetaValue)], n_layer, n_vocab| ModelSize { n_layer, n_vocab }.is_of(&header(keys), "glm4moe");
        assert_eq!([4, 5].map(|n| is(&[], n, None)), [true, false], "four of its five blocks run");
        assert!(!is(&[], 4, Some(3)), "a vocabulary nobody states is not the one asked for");
        let list = ("tokenizer.ggml.tokens", MetaValue::Array(["a", "b", "c"].map(|t| MetaValue::String(t.into())).to_vec()));
        assert_eq!([3, 4].map(|n| is(std::slice::from_ref(&list), 4, Some(n))), [true, false]);
        let both = [list, ("glm4moe.vocab_size", MetaValue::U32(4))];
        assert_eq!([3, 4].map(|n| is(&both, 4, Some(n))), [false, true], "the key comes first");
    }

    #[test]
    fn every_bound_is_accepted_and_one_past_it_is_refused() {
        let ok = [(1, 1, 1, 1), (512, 8, 2, 128), (1, 1 << 20, 1 << 20, 1), (1, 1 << 20, 1, 1), (1, 1, 1, 1 << 20), (1, 1 << 10, 1, 1 << 10)];
        for (n_block, n_head, n_head_kv, head_dim) in ok {
            check_header_shape(n_block, n_head, n_head_kv, head_dim).unwrap();
        }
        let refused = [
            ((0, 8, 2, 128), "block_count 0 "),
            ((513, 8, 2, 128), "block_count 513 "),
            ((u64::MAX, 8, 2, 128), "block_count"),
            ((1, 0, 1, 1), "head counts"),
            ((1, 1, 0, 1), "head counts"),
            ((1, 8, 3, 128), "GQA"),
            ((1, 8, 16, 128), "GQA"),
            ((1, 8, 2, 0), "head_dim"),
            ((1, (1 << 20) + 1, 1, 1), "are wider than"),
            ((1, 1, 1, (1 << 20) + 1), "are wider than"),
            ((1, 1 << 10, 1, (1 << 10) + 1), "are wider than"),
            ((1, 1 << 32, 1, 1 << 32), "are wider than"), // the product overflows 64 bits
        ];
        for ((n_block, n_head, n_head_kv, head_dim), want) in refused {
            let err = check_header_shape(n_block, n_head, n_head_kv, head_dim).unwrap_err().to_string();
            assert!(err.contains(want), "{want}: {err}");
        }
    }
}
