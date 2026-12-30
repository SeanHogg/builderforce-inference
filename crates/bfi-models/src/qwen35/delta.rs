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

use std::borrow::Borrow;

use anyhow::ensure;
use bfi_core::{Backend, GatedDeltaParams, Tensor};
use bfi_gguf::ModelHeader;

use super::projections::{LayerSource, Projections};
use super::ARCH_NAME;
use crate::arch::Parts;
use crate::hadamard::{fold_owned, Fold, VHeads};
use crate::state::SeqState;
use crate::step_memory::{Products, Values};
use crate::tutil;
use crate::weights::arch_usize;

/// The most values a delta layer may keep per sequence, in its state or its conv history:
/// 20 times the state of the largest known model (48 heads of 128 × 128).
const MAX_LAYER_STATE: usize = 1 << 24;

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
        dims.check_sizes()?;
        let inner = get("inner_size")?;
        ensure!(inner == dims.v_out(), "ssm.inner_size {inner} != {} heads of {}", dims.v_heads, dims.head_dim);
        Ok(dims)
    }

    /// Every size below, computed without overflow and bounded: the header alone decides
    /// what a sequence allocates.
    fn check_sizes(&self) -> anyhow::Result<()> {
        let largest = || {
            let (k_out, v_out) = (self.k_heads.checked_mul(self.head_dim)?, self.v_heads.checked_mul(self.head_dim)?);
            let channels = k_out.checked_mul(2)?.checked_add(v_out)?;
            Some(v_out.checked_mul(self.head_dim)?.max(channels.checked_mul(self.kernel)?))
        };
        ensure!(largest().is_some_and(|n| n <= MAX_LAYER_STATE), "{self:?} keeps over {MAX_LAYER_STATE} values a layer");
        Ok(())
    }

    /// The V heads, as a folded `ssm_out` may regroup them.
    pub(super) fn heads(&self) -> VHeads {
        VHeads { k_heads: self.k_heads, v_heads: self.v_heads, head_dim: self.head_dim }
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

    /// The one tensor a file may hold `[q | k | v]` and the gate z in.
    pub(super) fn qkv_z_parts(&self) -> Parts<2> {
        ("attn_qkv_gate.weight", [("attn_qkv.weight", self.channels()), ("attn_gate.weight", self.v_out())])
    }

    /// The same for beta and alpha.
    pub(super) fn beta_alpha_parts(&self) -> Parts<2> {
        ("ssm_beta_alpha.weight", [("ssm_beta.weight", self.v_heads), ("ssm_alpha.weight", self.v_heads)])
    }

    /// One layer's recurrent state.
    pub(super) fn state_shape(&self) -> [usize; 3] {
        [self.v_heads, self.head_dim, self.head_dim]
    }

    /// Bytes one layer keeps per sequence, all F32: its state and the conv's history.
    pub(super) fn layer_bytes(&self) -> u64 {
        let state = self.state_shape().iter().product::<usize>();
        4 * (state + (self.kernel - 1) * self.channels()) as u64
    }

    /// The values a token that a delta layer's attention holds at its fullest, from the normed
    /// row of `n_embd` to what `ssm_out` adds. `fused` when one tensor holds `[q | k | v]` and z,
    /// `folded` when the projections read a folded copy of the row.
    pub(super) fn held(&self, products: &Products, n_embd: Values, fused: bool, folded: bool) -> Values {
        let [channels, v_out, heads] = [self.channels(), self.v_out(), self.v_heads].map(|n| n as Values);
        // The second pair of projections folds the row again, so it stays while the first is made.
        let rows_in = if folded { 2 * n_embd } else { n_embd };
        let (made, cut) = if fused {
            let kept = if folded { n_embd } else { 0 };
            (products.made(n_embd, &[channels + v_out, 2 * heads]), kept + 2 * (channels + v_out) + 2 * heads)
        } else {
            (products.made(n_embd, &[channels, v_out, heads, heads]), 0)
        };
        // Beta as it came and through its sigmoid, alpha, and g.
        let gates = 4 * heads;
        let mixing = 2 * channels + v_out + gates;
        // Q, K and V beside z, the heads' outputs, and those in the tokens' order.
        let stepping = channels + 3 * v_out + gates;
        (rows_in + made).max(cut).max(mixing).max(stepping).max(v_out + products.added(v_out, n_embd, false))
    }
}

pub(super) struct DeltaAttn {
    dims: DeltaDims,
    /// `[q | k | v]` and `z`.
    qkv_z: Projections<2>,
    beta_alpha: Projections<2>,
    /// `[kernel, channels]`, a row per token of the window, the oldest first.
    conv: Tensor,
    dt_bias: Tensor,
    a: Tensor,
    norm: Tensor,
    pub(super) out: Tensor,
    out_fold: Option<Fold>,
}

impl DeltaAttn {
    pub(super) fn load(at: &mut LayerSource<'_, '_>, dims: DeltaDims, n_embd: usize) -> anyhow::Result<Self> {
        let heads = dims.v_heads;
        // The conv reads F32; a converter may store the kernel in a smaller type.
        let conv = at.matrix("ssm_conv1d.weight", dims.kernel, dims.channels())?;
        let conv = at.backend.dequant(&conv)?;
        ensure!(conv.shape.len() == 2, "blk.{}.ssm_conv1d.weight {:?} is not [channels, kernel]", at.layer, conv.shape);
        Ok(Self {
            dims,
            qkv_z: Projections::load(at, dims.qkv_z_parts(), n_embd)?,
            beta_alpha: Projections::load(at, dims.beta_alpha_parts(), n_embd)?,
            conv: tutil::transposed(&conv)?,
            dt_bias: at.vector("ssm_dt.bias", heads)?,
            a: at.vector("ssm_a", heads)?,
            norm: at.vector("ssm_norm.weight", dims.head_dim)?,
            out: at.matrix("ssm_out.weight", dims.v_out(), n_embd)?,
            out_fold: at.fold(&["ssm_out.weight"], dims.v_out())?,
        })
    }

    /// The input of `ssm_out` for the normed rows `h` of layer `i`, `[t, v_out]`.
    pub(super) fn forward(&self, b: &dyn Backend, h: impl Borrow<Tensor>, eps: f32, state: &mut SeqState, i: usize) -> anyhow::Result<Tensor> {
        let (t, dims) = (tutil::shape_of(h.borrow())[0], &self.dims);
        let ([qkv, z], [beta, alpha]) = self.qkv_z.project_with(&self.beta_alpha, b, h)?;

        let beta = b.sigmoid(&beta)?;
        let g = b.mul(&b.softplus(&b.add(&alpha, &self.dt_bias)?)?, &self.a)?;

        let held = state.host_mut()?;
        let mixed = b.silu(&b.conv1d_causal(qkv, &self.conv, held.conv_history(i))?)?;
        let parts = tutil::split_last(&mixed, &[dims.k_out(), dims.k_out(), dims.v_out()])?;
        drop(mixed);
        let mut parts = parts.into_iter().zip([dims.k_heads, dims.k_heads, dims.v_heads]);
        let mut heads = || {
            let (x, n) = parts.next().expect("split_last returns a part per size");
            tutil::reshape(x, vec![t, n, dims.head_dim])
        };
        let (q, k, v) = (b.l2_norm(&heads()?, eps)?, b.l2_norm(&heads()?, eps)?, heads()?);

        let memory = held.recurrent[i].get_or_insert_with(|| tutil::zeros_f32(dims.state_shape().to_vec()));
        let y = b.gated_delta_step(GatedDeltaParams { q: &q, k: &k, v: &v, g: &g, beta: &beta, state: memory })?;
        drop((q, k, v));
        let z = tutil::reshape(z, vec![t, dims.v_heads, dims.head_dim])?;
        let gated = b.swiglu(&z, &b.rms_norm(&y, &self.norm, eps)?)?;
        fold_owned(&self.out_fold, b, tutil::reshape(gated, vec![t, dims.v_out()])?)
    }
}

#[cfg(test)]
#[path = "delta_tests.rs"]
mod tests;
