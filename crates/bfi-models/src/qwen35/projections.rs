//! One qwen35 layer's tensors by name and shape, and its projections, which a GGUF stores
//! a tensor each or fused into one (a converter may do either).

use anyhow::{anyhow, ensure, Context};
use bfi_core::{Backend, Tensor};

use crate::tutil;
use crate::weights::{check_in_out, WeightSource};

/// The tensors of block `layer`.
#[derive(Clone, Copy)]
pub(super) struct LayerSource<'a> {
    pub(super) src: WeightSource<'a>,
    pub(super) backend: &'a dyn Backend,
    pub(super) layer: usize,
}

impl LayerSource<'_> {
    fn full_name(&self, name: &str) -> String {
        format!("blk.{}.{name}", self.layer)
    }

    fn has(&self, name: &str) -> bool {
        self.src.header().tensor(&self.full_name(name)).is_ok()
    }

    /// `blk.{layer}.{name}`, a matrix from `n_in` to `n_out`.
    pub(super) fn matrix(&self, name: &str, n_in: usize, n_out: usize) -> anyhow::Result<Tensor> {
        let w = self.src.load(self.backend, &self.full_name(name))?;
        check_in_out(&w, n_in, n_out, self.layer, name)?;
        Ok(w)
    }

    /// `blk.{layer}.{name}`, a vector of `len`.
    pub(super) fn vector(&self, name: &str, len: usize) -> anyhow::Result<Tensor> {
        let v = self.src.load(self.backend, &self.full_name(name))?;
        ensure!(v.n_elems() == len, "blk.{}.{name} shape {:?} != [{len}]", self.layer, v.shape);
        Ok(v)
    }
}

/// `N` projections of one input: a tensor each, or one whose rows are theirs in order.
pub(super) struct Projections<const N: usize> {
    weights: Vec<Tensor>,
    widths: [usize; N],
}

impl<const N: usize> Projections<N> {
    /// `fused` when the layer has it, else each of `parts` (name, width), all from `n_in`.
    pub(super) fn load(at: LayerSource<'_>, fused: &str, parts: [(&str, usize); N], n_in: usize) -> anyhow::Result<Self> {
        let widths = parts.map(|(_, width)| width);
        let weights = if at.has(fused) {
            vec![at.matrix(fused, n_in, widths.iter().sum())?]
        } else {
            parts.iter().map(|&(name, width)| at.matrix(name, n_in, width)).collect::<anyhow::Result<_>>()?
        };
        Ok(Self { weights, widths })
    }

    /// One tensor per projection, given.
    #[cfg(test)]
    pub(super) fn separate(weights: [Tensor; N]) -> Self {
        let widths = weights.each_ref().map(|w| w.shape[0]);
        Self { weights: weights.into(), widths }
    }

    /// The stored matrices, for one `matmul_many` with the layer's others.
    pub(super) fn weights(&self) -> impl Iterator<Item = &Tensor> {
        self.weights.iter()
    }

    /// The `N` outputs, from the products of [`Self::weights`] at the front of `products`.
    pub(super) fn outputs(&self, products: &mut impl Iterator<Item = Tensor>) -> anyhow::Result<[Tensor; N]> {
        let mut got: Vec<Tensor> = products.take(self.weights.len()).collect();
        if self.weights.len() != N {
            got = tutil::split_last(got.first().context("matmul_many: one output per weight")?, &self.widths)?;
        }
        got.try_into().map_err(|p: Vec<Tensor>| anyhow!("{} projections instead of {N}", p.len()))
    }
}
