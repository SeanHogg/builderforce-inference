//! `CpuBackend::rope` / `rope_multi`: rotary position embedding over `[tokens, heads,
//! dim]` (or `[tokens, dim]`).
//!
//! A rotation angle depends only on the token's position and the pair index, never on
//! the head or the layer, so a step's `(sin, cos)` pairs are computed ONCE
//! (`super::rope_angles`) and applied to every head of every layer's Q and K. Each angle
//! is the float expression a per-head loop evaluates, so the rotated values are the same
//! bits.
//!
//! The tokens are rotated in parallel on the step's pool. Each token runs the same float
//! operations alone, so the bits do not depend on the thread count.

use super::rope_angles::{angles, Angles, Pairing, Span};
use super::shape_err;
use crate::backend::RopeParams;
use crate::par;
use crate::tensor::Tensor;

/// Fewest values one rope task rotates: a decode step's token is one inline task.
const MIN_TASK_ELEMS: usize = 1 << 13;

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
    let row_len = n_heads * head_dim;
    if row_len == 0 {
        return Ok(());
    }
    let step = angles(head_dim, params, multi, pos);
    // The tasks borrow the table itself: the `Rc` stays on this thread.
    let step: &Angles = &step;
    if step.spans.is_empty() {
        return Ok(());
    }
    let per_task = (MIN_TASK_ELEMS / row_len).max(1);
    par::for_each_chunk_indexed(par::Pool::for_tokens(n_tokens), data, per_task * row_len, |c, part| {
        for (j, rows) in part.chunks_mut(row_len).enumerate() {
            rotate_token(rows, head_dim, &step.spans, step.token(c * per_task + j));
        }
    });
    Ok(())
}

/// Rotate every span of every `head_dim` row of one token by its `(sin, cos)` pairs
/// (`table`, span after span).
fn rotate_token(rows: &mut [f32], head_dim: usize, spans: &[Span], mut table: &[(f32, f32)]) {
    for sp in spans {
        let (pairs, rest) = table.split_at(sp.half);
        table = rest;
        for row in rows.chunks_mut(head_dim) {
            let row = &mut row[sp.offset..];
            for (i, &(sin, cos)) in pairs.iter().enumerate() {
                let (a, b) = match sp.pairing {
                    Pairing::Adjacent => (2 * i, 2 * i + 1),
                    Pairing::Neox => (i, i + sp.half),
                };
                let (x0, x1) = (row[a], row[b]);
                row[a] = x0 * cos - x1 * sin;
                row[b] = x0 * sin + x1 * cos;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scratch;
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

    #[test]
    fn regression_a_steps_angles_are_computed_once_for_all_its_layers() {
        // regression: every call (Q and K of every layer) recomputed the step's angles,
        // 2 · layers · tokens · pairs of them. They depend on the params and positions
        // alone: a step computes tokens · pairs per frequency base (gemma3 alternates two),
        // whatever its layer count, and every call keeps the reference's bits.
        let (h, d, fs) = (2, 32, 0.5);
        let bases = [10_007.0f32, 1_000_003.0];
        let params = bases.map(|freq_base| RopeParams {
            n_dims: d,
            n_ctx: 4096,
            freq_base,
            freq_scale: fs,
            ext_factor: 0.0,
            attn_factor: 1.25,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_rot: d,
            sections: None,
            neox: true,
        });
        let computed = || super::super::rope_angles::COMPUTED.with(|c| c.get());
        for (t, layers) in [(1, 2), (16, 12), (300, 36)] {
            let xs = synthetic_floats(t * h * d, 33);
            // Two steps: the second one's positions are new, so its angles are too.
            for start in [5, 5 + t as i32] {
                let pos: Vec<i32> = (start..start + t as i32).collect();
                let want = bases.map(|fb| {
                    let mut want = xs.clone();
                    for (i, row) in want.chunks_mut(d).enumerate() {
                        reference(row, pos[i / h] as f32, d, fb, fs, 1.25, true);
                    }
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                });
                let before = computed();
                for call in 0..2 * layers {
                    let layer = call / 2;
                    let mut x = Tensor::f32(vec![t, h, d], xs.clone());
                    rope_impl(&mut x, &pos, &params[layer % 2], false).unwrap();
                    let got: Vec<u32> = x.as_f32().unwrap().iter().map(|v| v.to_bits()).collect();
                    assert_eq!(got, want[layer % 2], "t={t} layer {layer}");
                }
                assert_eq!(computed() - before, 2 * t * (d / 2), "t={t} layers={layers}");
            }
        }
    }

    /// `x` rotated head by head by [`reference`], as bits.
    fn reference_bits(xs: &[f32], pos: &[i32], d: usize, p: &RopeParams) -> Vec<u32> {
        let mut want = xs.to_vec();
        let heads = xs.len() / d / pos.len();
        for (i, row) in want.chunks_mut(d).enumerate() {
            let at = pos[i / heads] as f32;
            let Some(sections) = p.sections else {
                reference(row, at, p.n_rot, p.freq_base, p.freq_scale, p.attn_factor, p.neox);
                continue;
            };
            // Whole sections only: one that does not fit the head ends the rotation.
            let mut rest = row;
            for ne in sections.iter().map(|pairs| 2 * pairs).filter(|&ne| ne > 0) {
                if ne > rest.len() {
                    break;
                }
                let (section, after) = std::mem::take(&mut rest).split_at_mut(ne);
                reference(section, at, ne, p.freq_base, p.freq_scale, p.attn_factor, false);
                rest = after;
            }
        }
        want.iter().map(|v| v.to_bits()).collect()
    }

    fn params(n_rot: usize) -> RopeParams {
        RopeParams {
            n_dims: 64,
            n_ctx: 4096,
            freq_base: 10_000.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_rot,
            sections: None,
            neox: true,
        }
    }

    #[test]
    fn regression_a_kept_table_serves_no_other_params_at_the_same_positions() {
        // regression: a step's table is kept and reused, so every param it depends on must
        // tell two tables apart. Each pair differs in one of them, at the same positions,
        // and is called alternately while both tables are kept.
        let (t, h, pos) = (3, 2, [2, 7, 901]);
        let neox = params(32);
        // `n_rot` 16 fits both head dims; the third 16-dim section fits only the wider.
        let multi = RopeParams { sections: Some([8, 8, 8, 0]), neox: false, ..params(16) };
        let cases = [
            ("freq_base", (64, neox.clone()), (64, RopeParams { freq_base: 1_000_000.0, ..neox.clone() })),
            ("freq_scale", (64, neox.clone()), (64, RopeParams { freq_scale: 0.5, ..neox.clone() })),
            ("attn_factor", (64, neox.clone()), (64, RopeParams { attn_factor: 1.25, ..neox.clone() })),
            ("n_rot", (64, neox.clone()), (64, RopeParams { n_rot: 48, ..neox.clone() })),
            ("neox", (64, neox.clone()), (64, RopeParams { neox: false, ..neox.clone() })),
            ("sections", (64, multi.clone()), (64, RopeParams { sections: Some([16, 8, 0, 0]), ..multi.clone() })),
            ("head_dim", (64, multi.clone()), (32, multi.clone())),
        ];
        for (field, a, b) in cases {
            for (d, p) in [&a, &b, &a, &b] {
                let xs = synthetic_floats(t * h * d, 41);
                let mut x = Tensor::f32(vec![t, h, *d], xs.clone());
                rope_impl(&mut x, &pos, p, p.sections.is_some()).unwrap();
                let got: Vec<u32> = x.as_f32().unwrap().iter().map(|v| v.to_bits()).collect();
                assert_eq!(got, reference_bits(&xs, &pos, *d, p), "{field}: d={d} {p:?}");
            }
        }
    }

    #[test]
    fn regression_two_tables_are_kept_and_a_large_one_for_its_own_step_only() {
        use super::super::rope_angles::{kept_bytes, COMPUTED};
        // Angles the call computed: 0 when it reused a kept table.
        let built = |freq_base: f32, d: usize, pos: &[i32]| {
            let before = COMPUTED.with(|c| c.get());
            angles(d, &RopeParams { freq_base, ..params(d) }, false, pos);
            COMPUTED.with(|c| c.get()) - before
        };
        let (d, pos) = (32, [1, 2, 3]);
        let one = pos.len() * d / 2;
        let calls = [(10.0, one), (20.0, one), (10.0, 0), (20.0, 0), (30.0, one), (20.0, 0), (10.0, one)];
        for (i, (base, want)) in calls.into_iter().enumerate() {
            assert_eq!(built(base, d, &pos), want, "call {i}: a third table drops the least recent");
        }

        // regression: a table over the 16 MiB cap was never kept, so a long prefill built
        // it again for Q and K of every layer. It lives until the next step's positions.
        let d = 1024;
        let fits = scratch::RETAIN_BYTES / std::mem::size_of::<(f32, f32)>() / (d / 2);
        let pos: Vec<i32> = (0..fits as i32 + 1).collect();
        assert_eq!(built(10.0, d, &pos), pos.len() * d / 2);
        assert_eq!(built(10.0, d, &pos), 0, "K of the same step reuses it");
        assert!(kept_bytes() > scratch::RETAIN_BYTES);
        assert_eq!(built(10.0, d, &pos[..1]), d / 2);
        assert!(kept_bytes() <= scratch::RETAIN_BYTES, "the next step drops it");
        // One token fewer is at the cap: kept across steps.
        assert_eq!(built(10.0, d, &pos[..fits]), fits * d / 2);
        assert_eq!(built(10.0, d, &pos[1..2]), d / 2);
        assert_eq!(built(10.0, d, &pos[..fits]), 0);
    }
}
