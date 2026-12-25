//! One qwen35 layer's tensors by name and shape, and its projections, which a GGUF stores
//! a tensor each or fused into one (a converter may do either).

use anyhow::{anyhow, ensure, Context};
use bfi_core::{Backend, Tensor};

use crate::hadamard::{folded, Fold, Folding};
use crate::tutil;
use crate::weights::{check_in_out, WeightSource};

/// The tensors of block `layer`.
#[derive(Clone, Copy)]
pub(super) struct LayerSource<'a> {
    pub(super) src: WeightSource<'a>,
    pub(super) backend: &'a dyn Backend,
    pub(super) layer: usize,
    pub(super) folding: Option<&'a Folding>,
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

    /// The fold of the layer's weights `names`, which read one input of `n_in` between them:
    /// all of them are folded, or none is.
    pub(super) fn fold(&self, names: &[&str], n_in: usize) -> anyhow::Result<Option<Fold>> {
        let Some(folding) = self.folding else {
            return Ok(None);
        };
        let of = |name: &&str| folding.of(&self.full_name(name), n_in);
        let mut folds = names.iter().map(of).collect::<anyhow::Result<Vec<_>>>()?;
        let n = folds.iter().flatten().count();
        ensure!(n == 0 || n == names.len(), "blk.{}: {names:?} read one input, but only some are Hadamard-folded", self.layer);
        Ok(folds.pop().flatten())
    }
}

/// `N` projections of one input: a tensor each, or one whose rows are theirs in order.
pub(super) struct Projections<const N: usize> {
    weights: Vec<Tensor>,
    widths: [usize; N],
    fold: Option<Fold>,
}

impl<const N: usize> Projections<N> {
    /// `fused` when the layer has it, else each of `parts` (name, width), all from `n_in`.
    pub(super) fn load(at: LayerSource<'_>, fused: &str, parts: [(&str, usize); N], n_in: usize) -> anyhow::Result<Self> {
        let widths = parts.map(|(_, width)| width);
        let stored = if at.has(fused) { vec![(fused, widths.iter().sum::<usize>())] } else { parts.to_vec() };
        let weights = stored.iter().map(|&(name, width)| at.matrix(name, n_in, width)).collect::<anyhow::Result<_>>()?;
        let names: Vec<&str> = stored.iter().map(|(name, _)| *name).collect();
        Ok(Self { weights, widths, fold: at.fold(&names, n_in)? })
    }

    /// One tensor per projection, given.
    #[cfg(test)]
    pub(super) fn separate(weights: [Tensor; N]) -> Self {
        let widths = weights.each_ref().map(|w| w.shape[0]);
        Self { weights: weights.into(), widths, fold: None }
    }

    /// The `N` projections of the rows `h`.
    pub(super) fn project(&self, b: &dyn Backend, h: &Tensor) -> anyhow::Result<[Tensor; N]> {
        let weights: Vec<&Tensor> = self.weights().collect();
        let input = folded(&self.fold, b, h)?;
        self.outputs(&mut b.matmul_many(&weights, &input)?.into_iter())
    }

    /// These projections and `other`'s of the same rows `h`: one `matmul_many` unless a
    /// fold makes their inputs differ.
    pub(super) fn project_with<const M: usize>(
        &self,
        other: &Projections<M>,
        b: &dyn Backend,
        h: &Tensor,
    ) -> anyhow::Result<([Tensor; N], [Tensor; M])> {
        if self.fold.is_some() || other.fold.is_some() {
            return Ok((self.project(b, h)?, other.project(b, h)?));
        }
        let weights: Vec<&Tensor> = self.weights().chain(other.weights()).collect();
        let mut products = b.matmul_many(&weights, h)?.into_iter();
        Ok((self.outputs(&mut products)?, other.outputs(&mut products)?))
    }

    /// The stored matrices.
    pub(super) fn weights(&self) -> impl Iterator<Item = &Tensor> {
        self.weights.iter()
    }

    /// The `N` outputs, from the products of [`Self::weights`] at the front of `products`.
    fn outputs(&self, products: &mut impl Iterator<Item = Tensor>) -> anyhow::Result<[Tensor; N]> {
        let mut got: Vec<Tensor> = products.take(self.weights.len()).collect();
        if self.weights.len() != N {
            got = tutil::split_last(got.first().context("matmul_many: one output per weight")?, &self.widths)?;
        }
        got.try_into().map_err(|p: Vec<Tensor>| anyhow!("{} projections instead of {N}", p.len()))
    }
}
