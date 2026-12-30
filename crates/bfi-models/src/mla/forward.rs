//! Attention in the compressed space. A position's cache row is `[c, k_pe]`: its compressed
//! numbers and the rotated part of its key. Each head's query is brought into that space, so
//! the backend's attention runs as for any model whose heads share one key.
//!
//! The values of a row are its first numbers, so the cache is given to the backend as both keys
//! and values, and the rest of every weighted row is left unused. No value is stored twice.
//!
//! In the compressed space every head has a whole row a token, many times a hidden row, so a
//! long prompt goes through in blocks of tokens (`LatentSpec::block_tokens`) and only the
//! outputs are kept for all of it. The heads' matrices run side by side on the step's threads.
//! Each token's numbers come from its own rows and the cache only, so its bits do not depend on
//! its batch, nor on its block.

use bfi_core::{for_each_part_step, in_step, with_sequential, Backend, RopeParams, Tensor};

use super::weights::LatentAttn;
use crate::state::SeqState;
use crate::tutil;
use crate::weights::last_dim;

/// What a block's rows need besides the weights: the norms' epsilon, the rows' positions and
/// the rotation.
type Rows<'a> = (f32, &'a [i32], &'a RopeParams);

impl LatentAttn {
    /// Attention of layer `i` over the hidden rows `x` at positions `pos`: their rows are added
    /// to `state`'s cache at `state.n`, which the caller advances after every layer. Returns
    /// the heads' outputs, `[t, n_head × n_value]`.
    pub(crate) fn run(&self, b: &dyn Backend, x: &Tensor, eps: f32, (pos, rope): (&[i32], &RopeParams), state: &mut SeqState, i: usize) -> anyhow::Result<Tensor> {
        let (t, n, width) = (pos.len(), state.n, self.spec.n_head * self.spec.n_value);
        let cache = &mut state.host_mut()?.k[i];
        let mut out = Vec::with_capacity(t * width);
        // The last block may be short, and is still a part of this step.
        in_step(t, || -> anyhow::Result<()> {
            for from in (0..t).step_by(self.spec.block_tokens) {
                let to = t.min(from + self.spec.block_tokens);
                let h = b.rms_norm(&tutil::rows(x, from..to)?, &self.norm, eps)?;
                let rows = (eps, &pos[from..to], rope);
                b.kv_store(cache, n + from, &self.keys(b, &h, rows)?)?;
                let q = self.queries(b, h, rows)?;
                let attended = b.attention_cached(&q, cache, cache, n + to)?;
                drop(q);
                let heads = by_head(b, &self.v_b, &attended, self.spec.kv_rank)?;
                drop(attended);
                out.extend_from_slice(tutil::as_f32(&by_token(&heads, None, 1.0)?)?);
            }
            Ok(())
        })?;
        Ok(tutil::f32_tensor(vec![t, width], out))
    }

    /// The cache rows of the normed hidden rows `h`, `[t, 1, row]`.
    fn keys(&self, b: &dyn Backend, h: &Tensor, (eps, pos, rope): Rows<'_>) -> anyhow::Result<Tensor> {
        let spec = &self.spec;
        let mut kv = tutil::split_last(&b.matmul_q(&self.kv_a, h)?, &[spec.kv_rank, spec.n_rot])?.into_iter();
        let compressed = b.rms_norm(&next(&mut kv)?, &self.kv_norm, eps)?;
        let mut k_pe = tutil::reshape(next(&mut kv)?, vec![pos.len(), 1, spec.n_rot])?;
        b.rope(&mut k_pe, pos, rope)?;
        by_token(&[compressed], Some(&k_pe), 1.0)
    }

    /// Every head's query for the normed hidden rows `h`, in the compressed space:
    /// `[t, n_head, row]`.
    fn queries(&self, b: &dyn Backend, h: Tensor, (eps, pos, rope): Rows<'_>) -> anyhow::Result<Tensor> {
        let spec = &self.spec;
        let q = match &self.q_a {
            Some((a, norm)) => b.matmul_q(&self.q, &b.rms_norm(&b.matmul_q(a, &h)?, norm, eps)?)?,
            None => b.matmul_q(&self.q, &h)?,
        };
        drop(h);
        let q = tutil::reshape(q, vec![pos.len(), spec.n_head, spec.n_plain + spec.n_rot])?;
        let mut parts = tutil::split_last(&q, &[spec.n_plain, spec.n_rot])?.into_iter();
        drop(q);
        let plain = next(&mut parts)?;
        let mut q_pe = next(&mut parts)?;
        b.rope(&mut q_pe, pos, rope)?;
        let heads = by_head(b, &self.k_b, &plain, spec.n_plain)?;
        drop(plain);
        by_token(&heads, Some(&q_pe), spec.q_scale)
    }
}

fn next(parts: &mut impl Iterator<Item = Tensor>) -> anyhow::Result<Tensor> {
    parts.next().ok_or_else(|| anyhow::anyhow!("a row has two parts"))
}

/// Each head's `ws` (`[n_out, n_in]`) applied to the first `n_in` numbers of its rows in `rows`
/// (`[t, heads, d]`): `[t, n_out]` a head. A head is one thread's work.
fn by_head(b: &dyn Backend, ws: &[Tensor], rows: &Tensor, n_in: usize) -> anyhow::Result<Vec<Tensor>> {
    let (d, values) = (last_dim(rows), tutil::as_f32(rows)?);
    let of_token = ws.len() * d;
    let t = values.len() / of_token.max(1);
    let n_out = ws.first().map_or(0, |w| w.n_elems() / n_in.max(1));
    let mut outs: Vec<Option<anyhow::Result<Tensor>>> = ws.iter().map(|_| None).collect();
    for_each_part_step(t, &mut outs, t * n_in * n_out, |head, out| {
        let mut own = Vec::with_capacity(t * n_in);
        for token in values.chunks_exact(of_token) {
            own.extend_from_slice(&token[head * d..][..n_in]);
        }
        let own = tutil::f32_tensor(vec![t, n_in], own);
        *out = Some(with_sequential(|| b.matmul_q(&ws[head], &own)));
    });
    outs.into_iter().flatten().collect()
}

/// `heads`, `[t, n]` each, as `[t, heads, n + m]`: every row followed by the same head's row of
/// `tail` (`[t, heads, m]`), if there is one, and all of it times `scale`.
fn by_token(heads: &[Tensor], tail: Option<&Tensor>, scale: f32) -> anyhow::Result<Tensor> {
    let n = heads.first().map_or(0, last_dim);
    let t = heads.first().map_or(0, |rows| rows.n_elems() / n.max(1));
    let heads = heads.iter().map(tutil::as_f32).collect::<anyhow::Result<Vec<_>>>()?;
    let (m, tail) = match tail {
        Some(rows) => (last_dim(rows), tutil::as_f32(rows)?),
        None => Default::default(),
    };
    let of_token = heads.len() * (n + m);
    let mut out = vec![0.0f32; t * of_token];
    let mut tokens: Vec<&mut [f32]> = out.chunks_exact_mut(of_token.max(1)).collect();
    for_each_part_step(t, &mut tokens, of_token, |j, token| {
        for (h, (head, row)) in heads.iter().zip(token.chunks_exact_mut(n + m)).enumerate() {
            let (first, rest) = row.split_at_mut(n);
            first.copy_from_slice(&head[j * n..][..n]);
            rest.copy_from_slice(&tail[(j * heads.len() + h) * m..][..m]);
            if scale != 1.0 {
                row.iter_mut().for_each(|v| *v *= scale);
            }
        }
    });
    Ok(tutil::f32_tensor(vec![t, heads.len(), n + m], out))
}
