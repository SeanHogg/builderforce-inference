//! The block and head counts a header may ask for: one rule for every loader and for the memory
//! fit (`bfi_runtime::fit`, by [`crate::check_header`]): `qwen3::parse_attention_config` applies it.

use anyhow::ensure;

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

#[cfg(test)]
mod tests {
    use super::*;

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
