//! One qwen35 layer's tensors by name and shape, and its projections, which a GGUF stores
//! a tensor each or fused into one (a converter may do either).

use std::borrow::Borrow;

use anyhow::{anyhow, ensure, Context};
use bfi_core::{Backend, Tensor};

use crate::arch::Parts;
use crate::hadamard::{Fold, Folding};
use crate::streamed::{required, Take};
use crate::tutil;
use crate::weights::check_in_out;

/// The tensors of block `layer`.
pub(super) struct LayerSource<'a, 't> {
    pub(super) take: &'a mut Take<'t>,
    pub(super) backend: &'a dyn Backend,
    pub(super) layer: usize,
    pub(super) folding: Option<&'a Folding>,
}

impl LayerSource<'_, '_> {
    fn full_name(&self, name: &str) -> String {
        format!("blk.{}.{name}", self.layer)
    }

    fn tensor(&mut self, name: &str) -> anyhow::Result<Tensor> {
        let name = self.full_name(name);
        required(self.take, self.backend, &name)
    }

    /// `blk.{layer}.{name}`, a matrix from `n_in` to `n_out`.
    pub(super) fn matrix(&mut self, name: &str, n_in: usize, n_out: usize) -> anyhow::Result<Tensor> {
        let w = self.tensor(name)?;
        check_in_out(&w, n_in, n_out, self.layer, name)?;
        Ok(w)
    }

    /// [`Self::matrix`], or `None` when the layer has no such tensor.
    fn optional_matrix(&mut self, name: &str, n_in: usize, n_out: usize) -> anyhow::Result<Option<Tensor>> {
        let full_name = self.full_name(name);
        let w = (self.take)(self.backend, &full_name)?;
        w.as_ref().map(|w| check_in_out(w, n_in, n_out, self.layer, name)).transpose()?;
        Ok(w)
    }

    /// `blk.{layer}.{name}`, a vector of `len`.
    pub(super) fn vector(&mut self, name: &str, len: usize) -> anyhow::Result<Tensor> {
        let v = self.tensor(name)?;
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
    /// `fused` when the layer has it, else each of `parts`, all from `n_in`.
    pub(super) fn load(at: &mut LayerSource<'_, '_>, (fused, parts): Parts<N>, n_in: usize) -> anyhow::Result<Self> {
        let widths = parts.map(|(_, width)| width);
        if let Some(w) = at.optional_matrix(fused, n_in, widths.iter().sum())? {
            return Ok(Self { weights: vec![w], widths, fold: at.fold(&[fused], n_in)? });
        }
        let weights = parts.iter().map(|&(name, width)| at.matrix(name, n_in, width)).collect::<anyhow::Result<_>>()?;
        Ok(Self { weights, widths, fold: at.fold(&parts.map(|(name, _)| name), n_in)? })
    }

    /// One tensor per projection, given.
    #[cfg(test)]
    pub(super) fn separate(weights: [Tensor; N]) -> Self {
        let widths = weights.each_ref().map(|w| w.shape[0]);
        Self { weights: weights.into(), widths, fold: None }
    }

    /// The `N` projections of the rows `h`, which are given back, when owned, before the
    /// products are cut into them.
    pub(super) fn project(&self, b: &dyn Backend, h: impl Borrow<Tensor>) -> anyhow::Result<[Tensor; N]> {
        let weights: Vec<&Tensor> = self.weights().collect();
        let products = match &self.fold {
            None => {
                let products = b.matmul_many(&weights, h.borrow())?;
                drop(h);
                products
            }
            Some(fold) => {
                let input = fold.apply(b, h.borrow())?;
                drop(h);
                b.matmul_many(&weights, &input)?
            }
        };
        self.outputs(&mut products.into_iter())
    }

    /// These projections and `other`'s of the same rows `h`: one `matmul_many` unless a
    /// fold makes their inputs differ.
    pub(super) fn project_with<const M: usize>(
        &self,
        other: &Projections<M>,
        b: &dyn Backend,
        h: impl Borrow<Tensor>,
    ) -> anyhow::Result<([Tensor; N], [Tensor; M])> {
        if self.fold.is_some() || other.fold.is_some() {
            let rows: &Tensor = h.borrow();
            return Ok((self.project(b, rows)?, other.project(b, h)?));
        }
        let weights: Vec<&Tensor> = self.weights().chain(other.weights()).collect();
        let mut products = b.matmul_many(&weights, h.borrow())?.into_iter();
        drop(h);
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
