//! Which layers of a model are recurrent (gated-delta / linear attention) and which are
//! full attention: the one reading of `{arch}.attention.layer_types`, used by the
//! `qwen35` load and by the memory fit (`bfi_runtime::fit`).
//!
//! A string entry names its kind (`full_attention`, `linear_attention`, …); an integer
//! entry is `0` for full attention and anything else for recurrent. A missing key or an
//! unreadable entry falls back to the architecture's default: `qwen35`'s 3+1 hybrid,
//! all full attention for every other architecture.

use bfi_gguf::{MetaValue, ModelHeader};

use crate::qwen35;

/// `true` per layer that is recurrent, `false` per full-attention layer.
pub fn recurrent_layers(h: &ModelHeader, arch: &str, n_layer: usize) -> Vec<bool> {
    let default = |il| default_is_recurrent(arch, il);
    if let Some(v) = h.get(&format!("{arch}.attention.layer_types")) {
        if let Some(ss) = v.as_string_array() {
            return (0..n_layer)
                .map(|i| match ss.get(i) {
                    Some(s) if is_full_kind(s) => false,
                    Some(s) if is_linear_kind(s) => true,
                    _ => default(i),
                })
                .collect();
        }
        if let MetaValue::Array(items) = v {
            return (0..n_layer)
                .map(|i| match items.get(i).and_then(|x| x.as_u64()) {
                    Some(0) => false,
                    Some(_) => true,
                    None => default(i),
                })
                .collect();
        }
    }
    (0..n_layer).map(default).collect()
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
