//! A layer's weights by GGUF name, checked, and the per-head matrices cut from their stacks.

use anyhow::{ensure, Context};
use bfi_core::{Backend, Tensor};
use bfi_gguf::ModelHeader;

use super::spec::LatentSpec;
use crate::host_ops::split_rows;
use crate::streamed::{required, Take};
use crate::tutil;
use crate::weight_memory::held_bytes;
use crate::weights::{check_in_out, last_dim};

/// The tensor that holds the matrix each head brings its queries into the compressed space with.
const K_B: &str = "attn_k_b";
/// The one that each head makes its output with.
const V_B: &str = "attn_v_b";
/// Both in one, which older files have.
const KV_B: &str = "attn_kv_b";

/// Whether tensor `name` is the weight called one of `parts` in its block.
fn is_one_of(name: &str, parts: &[&str]) -> bool {
    let part = name.strip_suffix(".weight").and_then(|name| name.rsplit_once('.'));
    part.is_some_and(|(_, part)| parts.contains(&part))
}

/// Whether tensor `name` is cut into a matrix per head.
pub(crate) fn is_stack(name: &str) -> bool {
    is_one_of(name, &[K_B, V_B, KV_B])
}

/// Whether tensor `name` holds both matrices of every head.
pub(crate) fn holds_both(name: &str) -> bool {
    is_one_of(name, &[KV_B])
}

/// What the matrices [`unsplit`] makes F32 take in memory over the rows they are made from,
/// in the `n_layer` layers of `h` that run.
pub(crate) fn widened_bytes(h: &ModelHeader, spec: &LatentSpec, n_layer: usize) -> anyhow::Result<u64> {
    let [rows, all] = [spec.n_plain, spec.n_plain + spec.n_value].map(|n| (spec.n_head * n) as u64);
    let as_f32 = rows * spec.kv_rank as u64 * 4;
    let mut widened = 0;
    for i in 0..n_layer {
        // A layer that has the matrix of its own loads that one.
        let Ok(both) = h.tensor(&format!("blk.{i}.{KV_B}.weight")) else { continue };
        if h.tensor(&format!("blk.{i}.{K_B}.weight")).is_err() {
            widened += as_f32.saturating_sub(held_bytes(both)? / all * rows);
        }
    }
    Ok(widened)
}

/// The attention half of a layer.
pub(crate) struct LatentAttn {
    pub(super) spec: LatentSpec,
    pub(super) norm: Tensor,
    /// The first step of queries made in two, and its norm.
    pub(super) q_a: Option<(Tensor, Tensor)>,
    /// The second step, or the only one.
    pub(super) q: Tensor,
    /// Hidden row → compressed numbers and the rotated part of the key.
    pub(super) kv_a: Tensor,
    pub(super) kv_norm: Tensor,
    /// By head: the plain part of a query → the compressed space.
    pub(super) k_b: Vec<Tensor>,
    /// By head: the compressed space → the head's output.
    pub(super) v_b: Vec<Tensor>,
    pub(crate) wo: Tensor,
    /// `k_b` was taken out of a tensor that held both, as F32.
    pub(crate) converted: bool,
}

impl LatentAttn {
    /// Layer `i`'s.
    pub(crate) fn load(spec: LatentSpec, i: usize, b: &dyn Backend, take: &mut Take<'_>) -> anyhow::Result<Self> {
        let LatentSpec { n_embd, n_head, kv_rank, n_plain, n_value, .. } = spec;
        let (k_b, v_b, converted) = match take(b, &format!("blk.{i}.{K_B}.weight"))? {
            Some(k_b) => {
                let v_b = required(take, b, &format!("blk.{i}.{V_B}.weight"))?;
                let k_b = matrices(b, k_b, [n_plain, kv_rank, n_head]).with_context(|| format!("blk.{i}.{K_B}"))?;
                (k_b, matrices(b, v_b, [kv_rank, n_value, n_head]).with_context(|| format!("blk.{i}.{V_B}"))?, false)
            }
            None => {
                let both = take(b, &format!("blk.{i}.{KV_B}.weight"))?;
                let both = both.with_context(|| format!("missing tensor blk.{i}.{K_B}.weight (nor is there an {KV_B})"))?;
                let (k_b, v_b) = unsplit(b, &both, &spec, i)?;
                (k_b, v_b, true)
            }
        };

        let mut w = |name: &str| required(take, b, &format!("blk.{i}.{name}.weight"));
        let n_query = n_head * (n_plain + spec.n_rot);
        let (q_a, q, q_in) = match spec.q_rank {
            Some(rank) => {
                let (a, norm) = (w("attn_q_a")?, w("attn_q_a_norm")?);
                check_in_out(&a, n_embd, rank, i, "attn_q_a")?;
                check_norm(&norm, rank, i, "attn_q_a_norm")?;
                (Some((a, norm)), w("attn_q_b")?, rank)
            }
            None => (None, w("attn_q")?, n_embd),
        };
        check_in_out(&q, q_in, n_query, i, if q_a.is_some() { "attn_q_b" } else { "attn_q" })?;
        let (norm, kv_a, kv_norm, wo) = (w("attn_norm")?, w("attn_kv_a_mqa")?, w("attn_kv_a_norm")?, w("attn_output")?);
        check_in_out(&kv_a, n_embd, spec.row(), i, "attn_kv_a_mqa")?;
        check_norm(&kv_norm, kv_rank, i, "attn_kv_a_norm")?;
        check_in_out(&wo, n_head * n_value, n_embd, i, "attn_output")?;
        Ok(Self { spec, norm, q_a, q, kv_a, kv_norm, k_b, v_b, wo, converted })
    }
}

fn check_norm(w: &Tensor, n: usize, i: usize, name: &str) -> anyhow::Result<()> {
    ensure!(w.n_elems() == n && last_dim(w) == n, "blk.{i}.{name} shape {:?} != [{n}]", w.shape);
    Ok(())
}

/// The `n` matrices from `n_in` to `n_out` that `stack` holds one after another.
fn matrices(b: &dyn Backend, stack: Tensor, [n_in, n_out, n]: [usize; 3]) -> anyhow::Result<Vec<Tensor>> {
    // A header leaves out the 1s at the end of a tensor's dims, the first of a shape.
    let bare = |shape: &[usize]| shape.iter().copied().skip_while(|&d| d == 1).collect::<Vec<_>>();
    let want = [n, n_out, n_in];
    ensure!(bare(&stack.shape) == bare(&want), "shape {:?} != expected {want:?}", stack.shape);
    split_rows(b, &tutil::reshape(stack, vec![n * n_out, n_in])?, &vec![n_out; n])
}

/// Layer `i`'s matrices of `both`: for each head the rows that make the plain part of its keys,
/// then those that make its values. The first are used the other way round, on the query, so
/// they are transposed, which no packed type can be: they become F32, which holds every
/// type's values exactly.
fn unsplit(b: &dyn Backend, both: &Tensor, spec: &LatentSpec, i: usize) -> anyhow::Result<(Vec<Tensor>, Vec<Tensor>)> {
    let rows = [spec.n_plain, spec.n_value];
    check_in_out(both, spec.kv_rank, spec.n_head * (rows[0] + rows[1]), i, KV_B)?;
    let mut parts = split_rows(b, both, &rows.repeat(spec.n_head)).with_context(|| format!("blk.{i}.{KV_B}"))?.into_iter();
    let (mut k_b, mut v_b) = (Vec::with_capacity(spec.n_head), Vec::with_capacity(spec.n_head));
    while let (Some(k), Some(v)) = (parts.next(), parts.next()) {
        let k = tutil::transposed(&b.dequant(&k)?)?;
        k_b.push(b.upload_f32(&k.shape, tutil::as_f32(&k)?)?);
        v_b.push(v);
    }
    Ok((k_b, v_b))
}

#[cfg(test)]
#[path = "weights_tests.rs"]
mod tests;
