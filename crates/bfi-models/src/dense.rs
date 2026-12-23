//! The weights every qwen-family layer has, whatever its attention: the two pre-norms,
//! the Q/K/V/O projections and the SwiGLU gate/up/down. qwen3 and qwen35 load and check
//! them here once; each adds only its own attention weights.

use anyhow::ensure;
use bfi_core::Tensor;

use crate::weights::{check_in_out, last_dim};

/// The shapes a layer's weights must have.
pub(crate) struct LayerDims {
    pub(crate) n_embd: usize,
    pub(crate) n_ff: usize,
    pub(crate) n_head: usize,
    pub(crate) n_head_kv: usize,
    pub(crate) head_dim: usize,
}

impl LayerDims {
    pub(crate) fn new(n_embd: usize, n_ff: usize, n_head: usize, n_head_kv: usize, head_dim: usize) -> Self {
        Self { n_embd, n_ff, n_head, n_head_kv, head_dim }
    }

    /// The Q projection's width, `n_head × head_dim`.
    pub(crate) fn q_out(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// The K (and V) projection's width, `n_head_kv × head_dim`.
    pub(crate) fn kv_out(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Layer `i`'s per-head Q/K RMSNorm weights are `head_dim` wide.
    pub(crate) fn check_qk_norm(&self, q_norm: &Tensor, k_norm: &Tensor, i: usize) -> anyhow::Result<()> {
        for (w, name) in [(q_norm, "attn_q_norm"), (k_norm, "attn_k_norm")] {
            ensure!(
                last_dim(w) == self.head_dim,
                "blk.{i}.{name} last dim {} != head_dim {}",
                last_dim(w),
                self.head_dim
            );
        }
        Ok(())
    }
}

/// A layer's norms and projections, as the forward pass reads them.
pub(crate) struct DenseWeights {
    pub(crate) attn_norm: Tensor,
    pub(crate) wq: Tensor,
    pub(crate) wk: Tensor,
    pub(crate) wv: Tensor,
    pub(crate) wo: Tensor,
    pub(crate) ffn_norm: Tensor,
    pub(crate) gate: Tensor,
    pub(crate) up: Tensor,
    pub(crate) down: Tensor,
}

impl DenseWeights {
    /// Layer `i`'s weights by GGUF name (`blk.{i}.attn_q.weight`, …) through `get`.
    pub(crate) fn load(i: usize, mut get: impl FnMut(&str) -> anyhow::Result<Tensor>) -> anyhow::Result<Self> {
        let mut w = |name: &str| get(&format!("blk.{i}.{name}.weight"));
        Ok(Self {
            attn_norm: w("attn_norm")?,
            wq: w("attn_q")?,
            wk: w("attn_k")?,
            wv: w("attn_v")?,
            wo: w("attn_output")?,
            ffn_norm: w("ffn_norm")?,
            gate: w("ffn_gate")?,
            up: w("ffn_up")?,
            down: w("ffn_down")?,
        })
    }

    /// Every projection of layer `i` against `dims` (errors name `blk.{i}.*`).
    pub(crate) fn check(&self, dims: &LayerDims, i: usize) -> anyhow::Result<()> {
        let (e, ff, q_out, kv_out) = (dims.n_embd, dims.n_ff, dims.q_out(), dims.kv_out());
        check_in_out(&self.wq, e, q_out, i, "attn_q")?;
        check_in_out(&self.wk, e, kv_out, i, "attn_k")?;
        check_in_out(&self.wv, e, kv_out, i, "attn_v")?;
        check_in_out(&self.wo, q_out, e, i, "attn_output")?;
        check_in_out(&self.gate, e, ff, i, "ffn_gate")?;
        check_in_out(&self.up, e, ff, i, "ffn_up")?;
        check_in_out(&self.down, ff, e, i, "ffn_down")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tutil::zeros_f32;

    const DIMS: LayerDims = LayerDims { n_embd: 4, n_ff: 6, n_head: 2, n_head_kv: 1, head_dim: 2 };

    #[test]
    fn new_keeps_the_argument_order() {
        let d = LayerDims::new(4, 6, 2, 1, 2);
        assert_eq!((d.n_embd, d.n_ff, d.n_head, d.n_head_kv, d.head_dim), (4, 6, 2, 1, 2));
        assert_eq!((d.q_out(), d.kv_out()), (4, 2));
    }

    fn layer(i: usize) -> DenseWeights {
        DenseWeights::load(i, |name| {
            let shape = match name.trim_start_matches(&format!("blk.{i}.")) {
                "attn_q.weight" => vec![4, 4],
                "attn_k.weight" | "attn_v.weight" => vec![2, 4],
                "attn_output.weight" => vec![4, 4],
                "ffn_gate.weight" | "ffn_up.weight" => vec![6, 4],
                "ffn_down.weight" => vec![4, 6],
                _ => vec![4],
            };
            Ok(zeros_f32(shape))
        })
        .unwrap()
    }

    #[test]
    fn load_names_every_weight_by_its_layer() {
        let mut names = Vec::new();
        DenseWeights::load(3, |name| {
            names.push(name.to_string());
            Ok(zeros_f32(vec![1]))
        })
        .unwrap();
        assert_eq!(names, [
            "blk.3.attn_norm.weight",
            "blk.3.attn_q.weight",
            "blk.3.attn_k.weight",
            "blk.3.attn_v.weight",
            "blk.3.attn_output.weight",
            "blk.3.ffn_norm.weight",
            "blk.3.ffn_gate.weight",
            "blk.3.ffn_up.weight",
            "blk.3.ffn_down.weight",
        ]);
    }

    #[test]
    fn check_passes_the_right_shapes_and_names_the_wrong_one() {
        layer(0).check(&DIMS, 0).unwrap();
        let mut bad = layer(5);
        bad.wv = zeros_f32(vec![4, 4]);
        let err = bad.check(&DIMS, 5).unwrap_err().to_string();
        assert!(err.starts_with("blk.5.attn_v shape [4, 4]"), "{err}");
    }

    #[test]
    fn the_qk_norms_must_be_head_dim_wide() {
        DIMS.check_qk_norm(&zeros_f32(vec![2]), &zeros_f32(vec![2]), 1).unwrap();
        let err = DIMS.check_qk_norm(&zeros_f32(vec![2]), &zeros_f32(vec![3]), 1).unwrap_err().to_string();
        assert_eq!(err, "blk.1.attn_k_norm last dim 3 != head_dim 2");
    }
}
