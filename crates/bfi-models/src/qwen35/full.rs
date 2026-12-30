//! The full-attention half of a qwen35 layer, after llama.cpp's `build_layer_attn`
//! (`src/models/qwen35.cpp`): qwen3's attention, with a gate per head that the Q
//! projection carries beside the query and that scales the attention output.

use std::borrow::Borrow;

use bfi_core::{Backend, RopeParams, Tensor};

use super::projections::{LayerSource, Projections};
use crate::arch::Parts;
use crate::dense::{LayerDims, QkNorm};
use crate::hadamard::{fold_owned, Fold};
use crate::state::SeqState;
use crate::step_memory::{Products, Values};
use crate::tutil;

pub(super) struct FullAttn {
    /// `attn_q` holds `[query | gate]` head after head: `2 × head_dim` rows a head.
    qkv: Projections<3>,
    q_norm: Tensor,
    k_norm: Tensor,
    pub(super) out: Tensor,
    out_fold: Option<Fold>,
}

/// The one tensor a file may hold Q, K and V in. Q's rows are the gate's too.
pub(super) fn qkv_parts(dims: &LayerDims) -> Parts<3> {
    dims.qkv_parts(2 * dims.q_out())
}

/// The values a token that a layer's attention holds at its fullest, from the normed row to what
/// `attn_output` adds. `fused` when one tensor holds the projections.
pub(super) fn held(products: &Products, dims: &LayerDims, fused: bool) -> Values {
    let [n_embd, q, kv] = [dims.n_embd, dims.q_out(), dims.kv_out()].map(|n| n as Values);
    let rows = 2 * q + 2 * kv;
    // The fused rows beside the ones cut from them; then the query's beside the query and the gate.
    let (made, cut) = if fused {
        (products.made(n_embd, &[rows]), 2 * rows)
    } else {
        (products.made(n_embd, &[2 * q, kv, kv]), 0)
    };
    let gated = 2 * q + rows;
    (n_embd + made).max(cut).max(gated).max(q + products.added(q, n_embd, false))
}

impl FullAttn {
    pub(super) fn load(at: &mut LayerSource<'_, '_>, dims: &LayerDims) -> anyhow::Result<Self> {
        Ok(Self {
            qkv: Projections::load(at, qkv_parts(dims), dims.n_embd)?,
            q_norm: at.vector("attn_q_norm.weight", dims.head_dim)?,
            k_norm: at.vector("attn_k_norm.weight", dims.head_dim)?,
            out: at.matrix("attn_output.weight", dims.q_out(), dims.n_embd)?,
            out_fold: at.fold(&["attn_output.weight"], dims.q_out())?,
        })
    }

    /// The input of `attn_output` for the normed rows `h` of layer `i`: the attention
    /// output times the gate's sigmoid, `[t, n_head × head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        b: &dyn Backend,
        dims: &LayerDims,
        h: impl Borrow<Tensor>,
        eps: f32,
        (pos, rope): (&[i32], &RopeParams),
        state: &mut SeqState,
        i: usize,
    ) -> anyhow::Result<Tensor> {
        let [q, k, v] = self.qkv.project(b, h)?;
        let [q, gate] = split_query_gate(q, dims)?;
        let norm = QkNorm { q: &self.q_norm, k: &self.k_norm, eps };
        let y = dims.full_attention(b, [q, k, v], norm, |x| b.rope(x, pos, rope), state, i)?;
        fold_owned(&self.out_fold, b, b.mul(&y, &b.sigmoid(&gate)?)?)
    }
}

/// The query and the gate of `[t, n_head × (head_dim + head_dim)]` rows, `[t, n_head ×
/// head_dim]` each.
fn split_query_gate(q: Tensor, dims: &LayerDims) -> anyhow::Result<[Tensor; 2]> {
    let (t, d) = (tutil::shape_of(&q)[0], dims.head_dim);
    let heads = tutil::reshape(q, vec![t * dims.n_head, 2 * d])?;
    let mut parts = tutil::split_last(&heads, &[d, d])?.into_iter();
    let mut joined = || tutil::reshape(parts.next().expect("split_last returns a part per size"), vec![t, dims.q_out()]);
    Ok([joined()?, joined()?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_the_gate_is_the_second_half_of_each_heads_q_rows() {
        // regression: `attn_q` was read as the query alone, so a converted GGUF's
        // [query | gate] rows were refused and no gate scaled the attention output.
        let dims = LayerDims::new(4, 4, 2, 1, 2);
        let rows = tutil::f32_tensor(vec![2, 8], (0..16).map(|v| v as f32).collect());
        let [q, gate] = split_query_gate(rows, &dims).unwrap();
        assert_eq!((q.shape.clone(), gate.shape.clone()), (vec![2, 4], vec![2, 4]));
        assert_eq!(tutil::as_f32(&q).unwrap(), &[0.0, 1.0, 4.0, 5.0, 8.0, 9.0, 12.0, 13.0]);
        assert_eq!(tutil::as_f32(&gate).unwrap(), &[2.0, 3.0, 6.0, 7.0, 10.0, 11.0, 14.0, 15.0]);
    }

    #[test]
    fn regression_the_attention_output_is_scaled_by_the_sigmoid_of_the_gate() {
        // One token attends only to itself, so the attention output is V for every head:
        // V times sigmoid(gate). The gate rows are 0 (a half) and huge (all of it).
        let dims = LayerDims::new(2, 4, 2, 1, 2);
        let m = |out: usize, rows: Vec<f32>| tutil::f32_tensor(vec![out, 2], rows);
        // Head 0's gate rows read nothing; head 1's read 100 · x[0].
        let q = m(8, [[1.0, 0.0], [0.0, 1.0], [0.0; 2], [0.0; 2], [1.0, 0.0], [0.0, 1.0], [100.0, 0.0], [100.0, 0.0]].concat());
        let unit = || m(2, vec![1.0, 0.0, 0.0, 1.0]);
        let ones = || tutil::ones_f32(vec![2]);
        let layer = FullAttn {
            qkv: Projections::separate([q, unit(), unit()]),
            q_norm: ones(),
            k_norm: ones(),
            out: tutil::zeros_f32(vec![2, 4]),
            out_fold: None,
        };
        let mut state = crate::test_fixtures::one_layer_state(1, 2, [0; 3]);
        let rope = RopeParams {
            n_dims: 2,
            n_ctx: 4,
            freq_base: 10_000.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_rot: 2,
            neox: true,
        };
        let x = tutil::f32_tensor(vec![1, 2], vec![1.0, 3.0]);
        let y = layer.forward(&bfi_core::CpuBackend, &dims, &x, 1e-6, (&[0], &rope), &mut state, 0).unwrap();
        for (got, want) in tutil::as_f32(&y).unwrap().iter().zip([0.5, 1.5, 1.0, 3.0]) {
            assert!((got - want).abs() < 1e-5, "{got} != {want}");
        }
    }
}
