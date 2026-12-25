//! `CpuBackend::rope` / `rope_multi`: rotary position embedding over `[tokens, heads,
//! dim]` (or `[tokens, dim]`).
//!
//! A rotation angle depends only on the token's position and the pair index, never on
//! the head, so each token's `(sin, cos)` pairs are computed ONCE into a small table and
//! applied to every head (the angles were recomputed — a `powf` and a `sin_cos` per
//! pair — for each head). `rope_multi` sections do the same per section: a section's
//! angles depend on the position and the pair index within it, so one table per
//! (token, section) serves every head. Each angle is the same float expression as
//! before, so the rotated values are the same bits.
//!
//! The spans a call rotates and each pair's divisor `freq_base^(2i / n_rot)` depend only
//! on the params, so they are computed ONCE per call ([`Span`]) — a `powf` per pair per
//! token before — and the tokens are rotated in parallel on the step's pool. Each token
//! runs the same float operations alone, so the bits do not depend on the thread count.

use std::cell::Cell;

use super::shape_err;
use crate::backend::RopeParams;
use crate::tensor::Tensor;
use crate::{par, scratch};

/// Fewest values one rope task rotates: a decode step's token is one inline task.
const MIN_TASK_ELEMS: usize = 1 << 13;

thread_local! {
    /// One token's `(sin, cos)` (times `attn_factor`) per rotated pair.
    static TABLE: Cell<Vec<(f32, f32)>> = const { Cell::new(Vec::new()) };
}

/// How a mode pairs the dims of a head and indexes the frequency of each pair.
#[derive(Clone, Copy)]
enum Pairing {
    /// GPT-J / llama: dims `(2i, 2i + 1)`, exponent `2i / n_rot`.
    Adjacent,
    /// llama.cpp NEOX (qwen2 / qwen3): dims `(i, i + n_rot/2)`, exponent `2i / n_rot`.
    Neox,
}

pub(super) fn rope_impl(x: &mut Tensor, pos: &[i32], params: &RopeParams, multi: bool) -> anyhow::Result<()> {
    let _ = (params.n_ctx, params.beta_fast, params.beta_slow, params.ext_factor);
    let (n_tokens, n_heads, head_dim) = match x.shape.as_slice() {
        &[tok, heads, dim] => (tok, heads, dim),
        &[tok, dim] => (tok, 1, dim),
        other => return Err(shape_err("rope", format!("expected [tokens, heads, dim], got {other:?}"))),
    };
    if pos.len() != n_tokens {
        return Err(shape_err("rope", format!("pos len {} != n_tokens {n_tokens}", pos.len())));
    }
    let data = x.as_f32_mut()?;
    let n_rot = if params.n_rot > 0 { params.n_rot.min(head_dim) } else { params.n_dims.min(head_dim) };
    let attn = if params.attn_factor == 0.0 { 1.0 } else { params.attn_factor };
    let fs = params.freq_scale;
    let spans = spans(head_dim, n_rot, params, multi);
    let row_len = n_heads * head_dim;
    if row_len == 0 || spans.is_empty() {
        return Ok(());
    }
    let per_task = (MIN_TASK_ELEMS / row_len).max(1);
    par::for_each_chunk_indexed(par::Pool::for_tokens(n_tokens), data, per_task * row_len, |c, part| {
        for (j, rows) in part.chunks_mut(row_len).enumerate() {
            rotate_token(rows, head_dim, pos[c * per_task + j] as f32, &spans, fs, attn);
        }
    });
    Ok(())
}

/// One rotated stretch of every head: dims `offset..` paired by `pairing`, `half` pairs,
/// pair `i`'s angle `pos · freq_scale / denom[i]`.
struct Span {
    offset: usize,
    half: usize,
    pairing: Pairing,
    /// `freq_base^(2i / n_rot)` per pair: the expression the per-token loop evaluated.
    denom: Vec<f32>,
}

/// The span over dims `offset..offset + n_rot` (cut to the head and, adjacent, to whole
/// pairs), or `None` when it holds no pair.
fn span(head_dim: usize, offset: usize, n_rot: usize, freq_base: f32, pairing: Pairing) -> Option<Span> {
    let n_rot = n_rot.min(head_dim.saturating_sub(offset));
    let n_rot = match pairing {
        Pairing::Adjacent => n_rot - (n_rot % 2),
        Pairing::Neox => n_rot,
    };
    let half = n_rot / 2;
    let denom = (0..half).map(|i| freq_base.powf((2 * i) as f32 / n_rot as f32)).collect();
    (half > 0).then_some(Span { offset, half, pairing, denom })
}

/// Every span a call rotates: one for `rope` (NEOX or adjacent) and section-less
/// `rope_multi`, one per section otherwise.
fn spans(head_dim: usize, n_rot: usize, params: &RopeParams, multi: bool) -> Vec<Span> {
    let fb = params.freq_base;
    let pairing = if !multi && params.neox { Pairing::Neox } else { Pairing::Adjacent };
    match (multi, params.sections) {
        (true, Some(sections)) => section_spans(head_dim, n_rot, sections, fb),
        _ => span(head_dim, 0, n_rot, fb, pairing).into_iter().collect(),
    }
}

/// `rope_multi` sections: each section's pairs, angles counted from the section start.
fn section_spans(head_dim: usize, n_rot: usize, sections: [usize; 4], freq_base: f32) -> Vec<Span> {
    let sum: usize = sections.iter().sum();
    let pair_counts = if n_rot >= 2 && sum == n_rot / 2 {
        sections
    } else if sum == n_rot {
        [sections[0] / 2, sections[1] / 2, sections[2] / 2, sections[3] / 2]
    } else {
        sections
    };
    let mut out = Vec::new();
    let mut offset = 0usize;
    for &npairs in &pair_counts {
        let ne = npairs.saturating_mul(2);
        if ne == 0 {
            continue;
        }
        if offset + ne > head_dim {
            break;
        }
        out.extend(span(head_dim, offset, ne, freq_base, Pairing::Adjacent));
        offset += ne;
    }
    out
}

/// Rotate every span of every `head_dim` row of one token at `pos`: per span, the
/// token's `(sin, cos)` table once, then each head.
fn rotate_token(rows: &mut [f32], head_dim: usize, pos: f32, spans: &[Span], freq_scale: f32, attn: f32) {
    for sp in spans {
        scratch::with(&TABLE, sp.half, (0.0, 0.0), |table| {
            for (sc, &den) in table.iter_mut().zip(&sp.denom) {
                let theta = (pos * freq_scale) / den;
                let (sin, cos) = theta.sin_cos();
                *sc = (sin * attn, cos * attn);
            }
            for row in rows.chunks_mut(head_dim) {
                let row = &mut row[sp.offset..];
                for (i, &(sin, cos)) in table.iter().enumerate() {
                    let (a, b) = match sp.pairing {
                        Pairing::Adjacent => (2 * i, 2 * i + 1),
                        Pairing::Neox => (i, i + sp.half),
                    };
                    let (x0, x1) = (row[a], row[b]);
                    row[a] = x0 * cos - x1 * sin;
                    row[b] = x0 * sin + x1 * cos;
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_gguf::synthetic_floats;

    /// The former per-head angle loops, verbatim.
    fn reference(row: &mut [f32], pos: f32, n_rot: usize, fb: f32, fs: f32, attn: f32, neox: bool) {
        let n_rot = n_rot.min(row.len());
        if neox {
            let half = n_rot / 2;
            for i in 0..half {
                let theta = (pos * fs) / fb.powf((2 * i) as f32 / n_rot as f32);
                let (sin, cos) = theta.sin_cos();
                let (cos, sin) = (cos * attn, sin * attn);
                let (x0, x1) = (row[i], row[i + half]);
                row[i] = x0 * cos - x1 * sin;
                row[i + half] = x0 * sin + x1 * cos;
            }
        } else {
            let n_rot = n_rot - (n_rot % 2);
            for i in (0..n_rot).step_by(2) {
                let theta = (pos * fs) / fb.powf(i as f32 / n_rot as f32);
                let (sin, cos) = theta.sin_cos();
                let (cos, sin) = (cos * attn, sin * attn);
                let (x0, x1) = (row[i], row[i + 1]);
                row[i] = x0 * cos - x1 * sin;
                row[i + 1] = x0 * sin + x1 * cos;
            }
        }
    }

    #[test]
    fn regression_one_angle_table_per_token_keeps_the_per_head_bits() {
        // regression: the angles were computed per head; the shared per-token table must
        // rotate every head to the same bits, both pairings, partial n_rot included.
        for (neox, n_rot) in [(true, 64), (false, 64), (true, 32), (false, 30)] {
            let (t, h, d) = (3, 4, 64);
            let xs = synthetic_floats(t * h * d, 9);
            let pos = [0, 7, 4093];
            let params = RopeParams {
                n_dims: d,
                n_ctx: 4096,
                freq_base: 1_000_000.0,
                freq_scale: 1.0,
                ext_factor: 0.0,
                attn_factor: 1.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                n_rot,
                sections: None,
                neox,
            };
            let mut x = Tensor::f32(vec![t, h, d], xs.clone());
            rope_impl(&mut x, &pos, &params, false).unwrap();
            let mut want = xs;
            for (i, row) in want.chunks_mut(d).enumerate() {
                reference(row, pos[i / h] as f32, n_rot, 1_000_000.0, 1.0, 1.0, neox);
            }
            for (a, b) in x.as_f32().unwrap().iter().zip(&want) {
                assert_eq!(a.to_bits(), b.to_bits(), "neox={neox} n_rot={n_rot}");
            }
        }
    }

    #[test]
    fn regression_rope_multi_sections_share_one_table_per_section_and_keep_the_bits() {
        // regression: each head recomputed every section's angles; one table per
        // (token, section) must give the bits of rotating each head's sections alone.
        let (t, h, d) = (2, 3, 64);
        let sections = [8, 8, 8, 0]; // pairs per section (sum == n_rot / 2)
        let xs = synthetic_floats(t * h * d, 10);
        let pos = [3, 900];
        let params = RopeParams {
            n_dims: 48,
            n_ctx: 4096,
            freq_base: 10_000.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_rot: 48,
            sections: Some(sections),
            neox: false,
        };
        let mut x = Tensor::f32(vec![t, h, d], xs.clone());
        rope_impl(&mut x, &pos, &params, true).unwrap();
        let mut want = xs;
        for (i, row) in want.chunks_mut(d).enumerate() {
            let mut offset = 0;
            for &pairs in &sections {
                let ne = 2 * pairs;
                if ne > 0 {
                    reference(&mut row[offset..offset + ne], pos[i / h] as f32, ne, 10_000.0, 1.0, 1.0, false);
                    offset += ne;
                }
            }
        }
        for (a, b) in x.as_f32().unwrap().iter().zip(&want) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn regression_parallel_tokens_and_hoisted_divisors_keep_the_bits() {
        // regression: tokens were rotated one after another, each recomputing
        // `freq_base.powf(..)` per pair; the divisors are now computed once per call and
        // a prefill's tokens split over the pool. Every value must keep its bits, at a
        // prefill size (many tasks) and at a decode size (one inline task).
        for (t, neox, n_rot) in [(96, true, 128), (96, false, 128), (40, true, 64), (1, true, 128), (7, false, 126)] {
            let (h, d) = (16, 128);
            let xs = synthetic_floats(t * h * d, 21);
            let pos: Vec<i32> = (0..t as i32).map(|i| 3 * i + 11).collect();
            let params = RopeParams {
                n_dims: d,
                n_ctx: 4096,
                freq_base: 1_000_000.0,
                freq_scale: 1.0,
                ext_factor: 0.0,
                attn_factor: 1.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                n_rot,
                sections: None,
                neox,
            };
            let mut x = Tensor::f32(vec![t, h, d], xs.clone());
            rope_impl(&mut x, &pos, &params, false).unwrap();
            let mut want = xs;
            for (i, row) in want.chunks_mut(d).enumerate() {
                reference(row, pos[i / h] as f32, n_rot, 1_000_000.0, 1.0, 1.0, neox);
            }
            for (a, b) in x.as_f32().unwrap().iter().zip(&want) {
                assert_eq!(a.to_bits(), b.to_bits(), "t={t} neox={neox} n_rot={n_rot}");
            }
        }
    }
}
