//! The normalized block Walsh-Hadamard transform behind Hadamard-folded weights, as a fast
//! transform: `log2(block)` passes of sums and differences instead of a `block × block`
//! matrix product.

use super::{last_dim, shape_err, tokens};
use crate::par;
use crate::tensor::Tensor;

/// Fewest values one task transforms: a decode step's row is one inline task.
const MIN_TASK_ELEMS: usize = 1 << 14;

/// `Backend::hadamard`. Every row is transformed alone, so its bits depend neither on the
/// thread count nor on the rows beside it.
pub(super) fn hadamard(x: &mut Tensor, block: usize, signs: Option<&[f32]>, inverse: bool) -> anyhow::Result<()> {
    let d = last_dim(&x.shape)?;
    if !block.is_power_of_two() || d == 0 || !d.is_multiple_of(block) {
        return Err(shape_err("hadamard", format!("blocks of {block} over rows of {d}")));
    }
    if let Some(s) = signs.filter(|s| s.len() != d) {
        return Err(shape_err("hadamard", format!("{} signs over rows of {d}", s.len())));
    }
    let (before, after) = if inverse { (None, signs) } else { (signs, None) };
    let scale = (block as f32).sqrt().recip();
    let n_tokens = tokens(x);
    let rows_per_task = (MIN_TASK_ELEMS / d).max(1);
    par::for_each_chunk_indexed(par::Pool::for_tokens(n_tokens), x.as_f32_mut()?, rows_per_task * d, |_, part| {
        for row in part.chunks_exact_mut(d) {
            flip(row, before);
            row.chunks_exact_mut(block).for_each(walsh_hadamard);
            row.iter_mut().for_each(|v| *v *= scale);
            flip(row, after);
        }
    });
    Ok(())
}

/// `row ⊙ signs` in place.
fn flip(row: &mut [f32], signs: Option<&[f32]>) {
    for (v, s) in row.iter_mut().zip(signs.unwrap_or_default()) {
        *v *= s;
    }
}

/// `v = H·v` in place for `H[i][j] = (-1)^popcount(i & j)`; `v.len()` is a power of two.
fn walsh_hadamard(v: &mut [f32]) {
    let mut half = 1;
    while half < v.len() {
        for pair in v.chunks_exact_mut(2 * half) {
            let (a, b) = pair.split_at_mut(half);
            for (x, y) in a.iter_mut().zip(b) {
                (*x, *y) = (*x + *y, *x - *y);
            }
        }
        half *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_gguf::synthetic_floats;

    fn signs(d: usize) -> Vec<f32> {
        synthetic_floats(d, 3).iter().map(|v| if *v < 0.0 { -1.0 } else { 1.0 }).collect()
    }

    fn run(x: &[f32], d: usize, block: usize, signs: Option<&[f32]>, inverse: bool) -> Vec<f32> {
        let mut t = Tensor::f32(vec![x.len() / d, d], x.to_vec());
        hadamard(&mut t, block, signs, inverse).unwrap();
        t.as_f32().unwrap().to_vec()
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= 1e-4, "{what}[{i}]: {g} != {w}");
        }
    }

    #[test]
    fn the_fast_transform_is_the_sylvester_matrix_product_per_block() {
        for (d, block) in [(8, 1), (8, 2), (8, 8), (24, 8), (128, 64)] {
            let (x, s) = (synthetic_floats(3 * d, 7), signs(d));
            let matrix = |row: &[f32]| -> Vec<f32> {
                let entry = |i: usize, j: usize| if (i & j).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                let scale = (block as f32).sqrt();
                let one = |b: &[f32], i| b.iter().enumerate().map(|(j, v)| entry(i, j) * v).sum::<f32>() / scale;
                row.chunks(block).flat_map(|b| (0..block).map(move |i| one(b, i))).collect()
            };
            let flipped = |row: &[f32]| row.iter().zip(&s).map(|(v, s)| v * s).collect::<Vec<_>>();
            let forward: Vec<f32> = x.chunks(d).flat_map(|r| matrix(&flipped(r))).collect();
            let inverse: Vec<f32> = x.chunks(d).flat_map(|r| flipped(&matrix(r))).collect();
            assert_close(&run(&x, d, block, Some(&s), false), &forward, "signs, then H");
            assert_close(&run(&x, d, block, Some(&s), true), &inverse, "H, then signs");
            let plain: Vec<f32> = x.chunks(d).flat_map(matrix).collect();
            assert_close(&run(&x, d, block, None, false), &plain, "no signs");
        }
    }

    #[test]
    fn the_inverse_undoes_the_transform_and_a_row_keeps_its_bits_alone() {
        // 600 rows split over the prefill pool, one row runs on the decode team.
        let (d, block) = (64, 32);
        let (x, s) = (synthetic_floats(600 * d, 5), signs(d));
        let all = run(&x, d, block, Some(&s), false);
        assert_close(&run(&all, d, block, Some(&s), true), &x, "round trip");
        for r in [0, 1, 299, 599] {
            let alone = run(&x[r * d..(r + 1) * d], d, block, Some(&s), false);
            assert!(alone.iter().zip(&all[r * d..]).all(|(a, b)| a.to_bits() == b.to_bits()), "row {r}");
        }
    }

    #[test]
    fn blocks_and_signs_that_do_not_fit_the_rows_are_refused() {
        let refused = |d: usize, block: usize, n_signs: usize| {
            let mut x = Tensor::f32(vec![1, d], vec![0.0; d]);
            hadamard(&mut x, block, Some(&vec![1.0; n_signs]), false).is_err()
        };
        assert!(!refused(8, 4, 8));
        assert!(refused(8, 3, 8) && refused(8, 0, 8) && refused(12, 8, 12) && refused(8, 4, 4));
    }
}
