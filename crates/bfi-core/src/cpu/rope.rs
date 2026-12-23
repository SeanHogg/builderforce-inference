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

use std::cell::Cell;

use super::shape_err;
use crate::backend::RopeParams;
use crate::scratch;
use crate::tensor::Tensor;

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
    let (fb, fs) = (params.freq_base, params.freq_scale);
    for (t, rows) in data.chunks_mut(n_heads * head_dim).enumerate() {
        let p = pos[t] as f32;
        match (multi, params.sections) {
            (true, Some(sections)) => apply_rope_multi(rows, head_dim, p, n_rot, sections, fb, fs, attn),
            (true, None) => rotate_heads(rows, head_dim, 0, p, n_rot, fb, fs, attn, Pairing::Adjacent),
            (false, _) if params.neox => rotate_heads(rows, head_dim, 0, p, n_rot, fb, fs, attn, Pairing::Neox),
            (false, _) => rotate_heads(rows, head_dim, 0, p, n_rot, fb, fs, attn, Pairing::Adjacent),
        }
    }
    Ok(())
}

/// Rotate dims `offset..offset + n_rot` of every `head_dim` row of one token.
#[allow(clippy::too_many_arguments)]
fn rotate_heads(rows: &mut [f32], head_dim: usize, offset: usize, pos: f32, n_rot: usize, freq_base: f32, freq_scale: f32, attn: f32, pairing: Pairing) {
    let n_rot = n_rot.min(head_dim.saturating_sub(offset));
    let n_rot = match pairing {
        Pairing::Adjacent => n_rot - (n_rot % 2),
        Pairing::Neox => n_rot,
    };
    let half = n_rot / 2;
    if half == 0 {
        return;
    }
    scratch::with(&TABLE, half, (0.0, 0.0), |table| {
        for (i, sc) in table.iter_mut().enumerate() {
            let theta = (pos * freq_scale) / freq_base.powf((2 * i) as f32 / n_rot as f32);
            let (sin, cos) = theta.sin_cos();
            *sc = (sin * attn, cos * attn);
        }
        for row in rows.chunks_mut(head_dim) {
            let row = &mut row[offset..];
            for (i, &(sin, cos)) in table.iter().enumerate() {
                let (a, b) = match pairing {
                    Pairing::Adjacent => (2 * i, 2 * i + 1),
                    Pairing::Neox => (i, i + half),
                };
                let (x0, x1) = (row[a], row[b]);
                row[a] = x0 * cos - x1 * sin;
                row[b] = x0 * sin + x1 * cos;
            }
        }
    });
}

/// `rope_multi` with sections over every head of one token: each section's pairs are
/// rotated with angles counted from the section start.
#[allow(clippy::too_many_arguments)]
fn apply_rope_multi(rows: &mut [f32], head_dim: usize, pos: f32, n_rot: usize, sections: [usize; 4], freq_base: f32, freq_scale: f32, attn: f32) {
    let sum: usize = sections.iter().sum();
    let pair_counts = if n_rot >= 2 && sum == n_rot / 2 {
        sections
    } else if sum == n_rot {
        [sections[0] / 2, sections[1] / 2, sections[2] / 2, sections[3] / 2]
    } else {
        sections
    };
    let mut offset = 0usize;
    for &npairs in &pair_counts {
        let ne = npairs.saturating_mul(2);
        if ne == 0 {
            continue;
        }
        if offset + ne > head_dim {
            break;
        }
        rotate_heads(rows, head_dim, offset, pos, ne, freq_base, freq_scale, attn, Pairing::Adjacent);
        offset += ne;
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
}
