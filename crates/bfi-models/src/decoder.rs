//! The batched decoder pass shared by every decoder-only architecture (qwen3, qwen35).
//!
//! An architecture implements [`Decoder`] (its layer stack and its output head) and returns
//! it from [`crate::Model::decoder`]; [`crate::Model::forward`] and
//! [`crate::Model::forward_each`] then run on it by default. The step checks, the token
//! embedding and the norm + lm_head live here once.

use anyhow::{anyhow, ensure};
use bfi_core::{Backend, Tensor};

use crate::state::{Logits, SeqState};
use crate::tutil;

/// A decoder-only stack: every layer over a batch of tokens, then the output head.
pub trait Decoder: Send + Sync {
    /// Every layer over `tokens`, committing their K/V (and recurrent state) to `state`.
    /// Returns the final hidden rows `[t, n_embd]`, before the output norm.
    fn hidden(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Tensor>;
    /// Output norm + lm_head over every row of `x` (`[t, n_embd]`) → `t` logit rows.
    fn head(&self, x: &Tensor) -> anyhow::Result<Vec<Logits>>;
}

/// Last-token logits: the stack over `tokens`, then the head over the last row only.
pub(crate) fn forward_last(
    d: &dyn Decoder,
    tokens: &[u32],
    pos: &[i32],
    state: &mut SeqState,
) -> anyhow::Result<Logits> {
    let x = d.hidden(tokens, pos, state)?;
    d.head(&tutil::last_row(&x)?)?
        .pop()
        .ok_or_else(|| anyhow!("forward: lm_head produced no logits"))
}

/// Every position's logits from one batched pass.
pub(crate) fn forward_rows(
    d: &dyn Decoder,
    tokens: &[u32],
    pos: &[i32],
    state: &mut SeqState,
) -> anyhow::Result<Vec<Logits>> {
    let x = d.hidden(tokens, pos, state)?;
    d.head(&x)
}

/// The start of every architecture's pass: [`embed_step`] after what `state` holds, and room in it
/// for the tokens' K/V. Nothing is written to `state` before, so an error leaves it as it was.
pub(crate) fn begin_step(
    b: &dyn Backend,
    tok_embd: &Tensor,
    tokens: &[u32],
    pos: &[i32],
    state: &mut SeqState,
    n_ctx: usize,
) -> anyhow::Result<Tensor> {
    let x = embed_step(b, tok_embd, tokens, pos, state.n, n_ctx)?;
    state.make_room(tokens.len(), n_ctx)?;
    Ok(x)
}

/// The checks every step makes (tokens present, one position per token, room in a KV cache
/// of `n_ctx` that already holds `n_past`), then the token embeddings `[t, n_embd]`.
pub(crate) fn embed_step(
    b: &dyn Backend,
    tok_embd: &Tensor,
    tokens: &[u32],
    pos: &[i32],
    n_past: usize,
    n_ctx: usize,
) -> anyhow::Result<Tensor> {
    ensure!(!tokens.is_empty(), "forward: empty token list");
    ensure!(
        pos.len() == tokens.len(),
        "forward: pos len {} != tokens {}",
        pos.len(),
        tokens.len()
    );
    let t = tokens.len();
    ensure!(
        n_past + t <= n_ctx,
        "forward: KV overflow n={n_past} + t={t} > n_ctx={n_ctx}"
    );
    let ids: Vec<i32> = tokens.iter().map(|&tok| tok as i32).collect();
    b.get_rows(tok_embd, &ids)
}

/// The lm_head: `output.weight`, or the token embedding itself when tied (`None`).
pub(crate) fn lm_head<'a>(output: &'a Option<Tensor>, tok_embd: &'a Tensor) -> &'a Tensor {
    output.as_ref().unwrap_or(tok_embd)
}

/// RMS output norm (`norm`, `eps`), then [`logit_head`].
pub(crate) fn norm_head(
    b: &dyn Backend,
    x: &Tensor,
    norm: &Tensor,
    eps: f32,
    lm_head: &Tensor,
    n_vocab: usize,
) -> anyhow::Result<Vec<Logits>> {
    logit_head(b, &b.rms_norm(x, norm, eps)?, lm_head, n_vocab)
}

/// `lm_head` over the normed rows `x`, one `n_vocab` logit row per row of `x`.
pub(crate) fn logit_head(b: &dyn Backend, x: &Tensor, lm_head: &Tensor, n_vocab: usize) -> anyhow::Result<Vec<Logits>> {
    let rows = tutil::logit_rows(b.matmul_q(lm_head, x)?, n_vocab)?;
    ensure!(rows.len() == tutil::shape_of(x)[0], "lm_head rows {} != hidden rows", rows.len());
    Ok(rows)
}

#[cfg(test)]
#[path = "decoder_tests.rs"]
mod tests;
