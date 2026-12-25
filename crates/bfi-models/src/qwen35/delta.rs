//! The gated-delta (linear attention) half of a qwen35 layer, after llama.cpp's
//! `build_layer_attn_linear` (`src/models/qwen35.cpp`):
//!
//! ```text
//! qkv, z      = projections of h          beta, alpha = projections of h
//! q, k, v     = silu(causal conv(qkv))    q, k L2-normed per head
//! g           = softplus(alpha + ssm_dt.bias) · ssm_a      (ssm_a is negative)
//! y           = gated delta net(q, k, v, g, sigmoid(beta))
//! out         = ssm_out · (rms_norm(y, ssm_norm) ⊙ silu(z))
//! ```

use anyhow::ensure;
use bfi_core::{Backend, GatedDeltaParams, Tensor};
use bfi_gguf::ModelHeader;

use super::projections::{LayerSource, Projections};
use super::ARCH_NAME;
use crate::state::SeqState;
use crate::tutil;
use crate::weights::arch_usize;

/// The delta layers' own shape (`{arch}.ssm.*`), apart from the full layers' heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DeltaDims {
    /// Q/K heads; V head `h` reads Q/K head `h % k_heads`.
    pub(super) k_heads: usize,
    /// V heads, each with its own state matrix.
    pub(super) v_heads: usize,
    /// Width of every Q, K and V head.
    pub(super) head_dim: usize,
    /// Tokens the causal conv sees, the current one included.
    pub(super) kernel: usize,
}

impl DeltaDims {
    pub(super) fn parse(h: &ModelHeader) -> anyhow::Result<Self> {
        let get = |field: &str| arch_usize(h, ARCH_NAME, &format!("ssm.{field}"));
        let dims = Self {
            k_heads: get("group_count")?,
            v_heads: get("time_step_rank")?,
            head_dim: get("state_size")?,
            kernel: get("conv_kernel")?,
        };
        ensure!(dims.k_heads > 0 && dims.v_heads > 0 && dims.head_dim > 0 && dims.kernel > 0, "zero in {dims:?}");
        ensure!(dims.v_heads.is_multiple_of(dims.k_heads), "{} V heads over {} Q/K heads", dims.v_heads, dims.k_heads);
        let inner = get("inner_size")?;
        ensure!(inner == dims.v_out(), "ssm.inner_size {inner} != {} heads of {}", dims.v_heads, dims.head_dim);
        Ok(dims)
    }

    /// Q's (and K's) width.
    fn k_out(&self) -> usize {
        self.k_heads * self.head_dim
    }

    /// V's (and the gate z's) width.
    fn v_out(&self) -> usize {
        self.v_heads * self.head_dim
    }

    /// The conv's channels: Q, K and V side by side.
    fn channels(&self) -> usize {
        2 * self.k_out() + self.v_out()
    }

    /// One layer's recurrent state.
    pub(super) fn state_shape(&self) -> [usize; 3] {
        [self.v_heads, self.head_dim, self.head_dim]
    }
}

pub(super) struct DeltaAttn {
    dims: DeltaDims,
    /// `[q | k | v]` and `z`.
    qkv_z: Projections<2>,
    beta_alpha: Projections<2>,
    /// `[channels, kernel]`, oldest token first.
    conv: Tensor,
    dt_bias: Tensor,
    a: Tensor,
    norm: Tensor,
    pub(super) out: Tensor,
}

impl DeltaAttn {
    pub(super) fn load(at: LayerSource<'_>, dims: DeltaDims, n_embd: usize) -> anyhow::Result<Self> {
        let heads = dims.v_heads;
        Ok(Self {
            dims,
            qkv_z: Projections::load(
                at,
                "attn_qkv_gate.weight",
                [("attn_qkv.weight", dims.channels()), ("attn_gate.weight", dims.v_out())],
                n_embd,
            )?,
            beta_alpha: Projections::load(
                at,
                "ssm_beta_alpha.weight",
                [("ssm_beta.weight", heads), ("ssm_alpha.weight", heads)],
                n_embd,
            )?,
            // The conv reads F32; a converter may store the kernel in a smaller type.
            conv: at.backend.dequant(&at.matrix("ssm_conv1d.weight", dims.kernel, dims.channels())?)?,
            dt_bias: at.vector("ssm_dt.bias", heads)?,
            a: at.vector("ssm_a", heads)?,
            norm: at.vector("ssm_norm.weight", dims.head_dim)?,
            out: at.matrix("ssm_out.weight", dims.v_out(), n_embd)?,
        })
    }

    /// The input of `ssm_out` for the normed rows `h` of layer `i`, `[t, v_out]`.
    pub(super) fn forward(&self, b: &dyn Backend, h: &Tensor, eps: f32, state: &mut SeqState, i: usize) -> anyhow::Result<Tensor> {
        let (t, dims) = (tutil::shape_of(h)[0], &self.dims);
        let weights: Vec<&Tensor> = self.qkv_z.weights().chain(self.beta_alpha.weights()).collect();
        let mut products = b.matmul_many(&weights, h)?.into_iter();
        let [qkv, z] = self.qkv_z.outputs(&mut products)?;
        let [beta, alpha] = self.beta_alpha.outputs(&mut products)?;

        let beta = b.sigmoid(&beta)?;
        let g = b.mul(&b.softplus(&b.add(&alpha, &self.dt_bias)?)?, &self.a)?;

        let mixed = b.silu(&causal_conv(b, &self.conv, qkv, state.conv_history(i))?)?;
        let parts = tutil::split_last(&mixed, &[dims.k_out(), dims.k_out(), dims.v_out()])?;
        let mut parts = parts.into_iter().zip([dims.k_heads, dims.k_heads, dims.v_heads]);
        let mut heads = || {
            let (x, n) = parts.next().expect("split_last returns a part per size");
            tutil::reshape(x, vec![t, n, dims.head_dim])
        };
        let (q, k, v) = (b.l2_norm(&heads()?, eps)?, b.l2_norm(&heads()?, eps)?, heads()?);

        let memory = state.recurrent[i].get_or_insert_with(|| tutil::zeros_f32(dims.state_shape().to_vec()));
        let y = b.gated_delta_step(GatedDeltaParams { q: &q, k: &k, v: &v, g: &g, beta: &beta, state: memory })?;
        let z = tutil::reshape(z, vec![t, dims.v_heads, dims.head_dim])?;
        let gated = b.swiglu(&z, &b.rms_norm(&y, &self.norm, eps)?)?;
        tutil::reshape(gated, vec![t, dims.v_out()])
    }
}

/// `x` (`[t, channels]`) through the causal conv `kernel` (`[channels, k]`).
///
/// `history` ([`SeqState::conv_history`]) is the conv's last `min(n, k - 1)` input rows:
/// they go in front of this call's, so a token's window reaches the same rows, in the same
/// order, however the sequence is cut into calls.
fn causal_conv(b: &dyn Backend, kernel: &Tensor, new: Tensor, history: &mut Option<Tensor>) -> anyhow::Result<Tensor> {
    let (held, x) = match history.as_ref() {
        Some(h) => (h.shape[0], tutil::concat_rows(h, &new)?),
        None => (0, new),
    };
    let mut mixed = b.conv1d_causal(&x, kernel)?;
    let n = x.shape[0];
    if held > 0 {
        mixed = tutil::rows(&mixed, held..n)?;
    }
    let keep = kernel.shape.last().map_or(0, |k| k.saturating_sub(1)).min(n);
    *history = (keep > 0).then(|| tutil::rows(&x, n - keep..n)).transpose()?;
    Ok(mixed)
}

#[cfg(test)]
#[path = "delta_tests.rs"]
mod tests;
