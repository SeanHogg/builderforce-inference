//! What a RoPE rotates by, worked out once per parameter set: the frequency of every pair
//! and the magnitude of the rotation. Every path reads it from here, so the CPU backend
//! (native and wasm) and the GPU-resident engine cannot disagree on a scaled model.
//!
//! The scaling is ggml's (`rope_yarn` and `ggml_rope_yarn_corr_dims` at llama.cpp b13628).
//! `freq_scale` alone is linear scaling: every pair turns `freq_scale` times as fast. YaRN
//! (`ext_factor != 0`) keeps the fast pairs, which turn many times within the original
//! context, at their trained frequency, scales the slow ones, and blends the pairs between.
//! It also stretches the rotated values by `1 + 0.1 · ln(1 / freq_scale)`.

use std::f32::consts::PI;

use crate::backend::RopeParams;

/// The pairs one head rotates.
#[derive(Clone, Debug, PartialEq)]
pub struct RopePairs {
    /// `freq_base^(2i / n_rot)` of pair `i`.
    pub denom: Vec<f32>,
    /// What pair `i`'s position is multiplied by before the division: `freq_scale` without
    /// YaRN, between it and 1 with YaRN.
    pub scale: Vec<f32>,
}

impl RopePairs {
    /// Pair `i`'s angle per position, `scale[i] / denom[i]`.
    pub fn inv_freq(&self) -> Vec<f32> {
        self.scale.iter().zip(&self.denom).map(|(s, d)| s / d).collect()
    }
}

impl RopeParams {
    /// The dims of a `head_dim`-wide head that are rotated: `n_rot` (else `n_dims`), cut to
    /// the head.
    pub fn rotated_dims(&self, head_dim: usize) -> usize {
        let n_rot = if self.n_rot > 0 { self.n_rot } else { self.n_dims };
        n_rot.min(head_dim)
    }

    /// The pairs of a `head_dim`-wide head.
    pub fn pairs(&self, head_dim: usize) -> RopePairs {
        let n_rot = match self.rotated_dims(head_dim) {
            n if self.neox => n,
            n => n - n % 2,
        };
        let half = n_rot / 2;
        RopePairs {
            denom: (0..half).map(|i| self.freq_base.powf((2 * i) as f32 / n_rot as f32)).collect(),
            scale: self.pair_scales(n_rot, half),
        }
    }

    /// What the rotated values are multiplied by.
    pub fn magnitude(&self) -> f32 {
        let attn = if self.attn_factor == 0.0 { 1.0 } else { self.attn_factor };
        match self.ext_factor == 0.0 {
            true => attn,
            false => attn * (1.0 + 0.1 * (1.0 / self.freq_scale).ln()),
        }
    }

    fn pair_scales(&self, n_rot: usize, half: usize) -> Vec<f32> {
        if self.ext_factor == 0.0 {
            return vec![self.freq_scale; half];
        }
        let (low, high) = self.blended_pairs(n_rot);
        (0..half)
            .map(|i| {
                let slow = ((i as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
                let trained = (1.0 - slow) * self.ext_factor;
                self.freq_scale * (1.0 - trained) + trained
            })
            .collect()
    }

    /// The pairs YaRN blends between: up to the first, which turns `beta_fast` times within
    /// the original context, a pair keeps its frequency; from the second, which turns
    /// `beta_slow` times, it is scaled in full.
    fn blended_pairs(&self, n_rot: usize) -> (f32, f32) {
        let pair_turning = |turns: f32| {
            n_rot as f32 * (self.n_ctx as f32 / (turns * 2.0 * PI)).ln() / (2.0 * self.freq_base.ln())
        };
        let (low, high) = (pair_turning(self.beta_fast).floor(), pair_turning(self.beta_slow).ceil());
        (low.max(0.0), high.min(n_rot as f32 - 1.0))
    }
}

#[cfg(test)]
#[path = "rope_tests.rs"]
pub(crate) mod tests;
