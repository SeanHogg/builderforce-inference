//! The active level's [`super::prefill::AttnPanels`] against what each entry stands for: its
//! `dot_f32` and `axpy` per (row, key), bit for bit (its softmax: `cpu::elementwise_simd_tests`).

use super::prefill::{active, AttnPanels, Lanes, PANEL_ROWS};
use super::{axpy, dot_f32};
use crate::skip_test;
use bfi_gguf::synthetic_floats as floats;

fn panels() -> Option<&'static AttnPanels> {
    let p = active().panels.as_ref();
    if p.is_none() {
        skip_test("no attention panels at this level");
    }
    p
}

fn lane(scores: &[Lanes], r: usize) -> Vec<u32> {
    scores.iter().map(|s| s.0[r].to_bits()).collect()
}

#[test]
fn panel_scores_equal_the_levels_dot_per_pair() {
    let Some(p) = panels() else { return };
    for d in [1, 2, 3, 4, 5].map(|n| n * p.step) {
        for n in [1, 2, 7, 15, 16] {
            for n_keys in 0..=9 {
                let stride = 3 * d;
                let (keys, q) = (floats(n_keys * stride + d, 5), floats(n * d, 6 + n as u32));
                let queries: Vec<&[f32]> = q.chunks_exact(d).collect();
                let mut panel = vec![Lanes([f32::NAN; PANEL_ROWS]); d];
                (p.pack)(&queries, &mut panel);
                let mut got = vec![Lanes([f32::NAN; PANEL_ROWS]); n_keys];
                (p.score)(&panel, &keys, stride, 0.3, &mut got);
                for (r, q) in queries.iter().enumerate() {
                    let want: Vec<u32> = (0..n_keys).map(|s| (dot_f32(&keys[s * stride..s * stride + d], q) * 0.3).to_bits()).collect();
                    assert_eq!(lane(&got, r), want, "d={d} rows={n} keys={n_keys} row {r}");
                }
            }
        }
    }
}

#[test]
fn a_panels_sum_equals_the_levels_axpy_per_key_with_zero_weights_skipped() {
    let Some(p) = panels() else { return };
    for d in [1, 2, 3, 4, 5].map(|n| n * p.step) {
        for n in 1..=PANEL_ROWS {
            for keys in [0, 1, 7, 8, 9, 33] {
                for zeros in [false, true] {
                    let stride = 2 * d;
                    let mut v = floats(keys * stride + d, 7);
                    let mut w: Vec<Lanes> = floats(keys * PANEL_ROWS, 8).chunks_exact(PANEL_ROWS).map(|c| Lanes(c.try_into().unwrap())).collect();
                    if zeros && keys > 1 {
                        // Skipped by every row, so its value row, which is not finite, must not count.
                        w[1] = Lanes::ZERO;
                        v[stride..stride + d].fill(f32::INFINITY);
                        // And some rows skip a key that others add.
                        w[0].0[..n / 2].fill(0.0);
                    }
                    let start = floats(n * d, 20);
                    let (mut got, mut want) = (start.clone(), start);
                    (p.add)(&mut got.chunks_mut(d).collect::<Vec<_>>(), &w, &v, stride);
                    for (r, o) in want.chunks_mut(d).enumerate() {
                        for (s, w) in w.iter().enumerate().filter(|(_, w)| w.0[r] != 0.0) {
                            axpy(o, w.0[r], &v[s * stride..s * stride + d]);
                        }
                    }
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&got), bits(&want), "d={d} rows={n} keys={keys} zeros={zeros}");
                }
            }
        }
    }
}

#[test]
fn panels_refuse_rows_that_do_not_fit() {
    let Some(p) = panels() else { return };
    use super::prefill_tests::assert_refused;
    let (d, row) = (p.step, vec![0.0f32; p.step]);
    assert_refused(|| (p.pack)(&[&row[1..]], &mut vec![Lanes::ZERO; d]), "pack");
    assert_refused(|| (p.add)(&mut [&mut row.clone()[..]], &[Lanes::ZERO; 2], &row, d), "add_panel");
}
