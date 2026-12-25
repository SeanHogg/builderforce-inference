//! The tile instructions against the sums they stand for.

use super::*;
use crate::simd::tests::skip_note;

fn bytes(n: usize, seed: i32) -> Vec<i8> {
    (0..n as i32).map(|i| ((i + seed) * 73 % 256 - 128) as i8).collect()
}

/// `Σ_k acts[t][4k..4k+4] · weights[k][4n..4n+4]`.
fn cell(acts: &[i8], stride: usize, weights: &[i8], steps: usize, t: usize, n: usize) -> i32 {
    (0..4 * steps).map(|i| i32::from(acts[t * stride + i]) * i32::from(weights[i / 4 * 64 + 4 * n + i % 4])).sum()
}

#[test]
fn a_product_is_the_exact_sum_at_every_shape() {
    if !amx_int8() {
        return skip_note("AMX int8 not available");
    }
    for tokens in [1, 2, 7, 16] {
        for steps in [1, 8, 16] {
            let stride = 4 * steps + 12;
            let (a, w) = (bytes(tokens * stride, 5), bytes(64 * steps, 9));
            let mut out = Cells([[-1; 16]; TILE_ROWS]);
            // SAFETY: detected above; the slices have the configured shape.
            unsafe {
                let _tiles = Tiles::configure(tokens, steps);
                product(a.as_ptr().cast(), stride, w.as_ptr().cast(), &mut out);
            }
            for (t, row) in out.0.iter().enumerate() {
                for (n, &got) in row.iter().enumerate() {
                    // Rows past the configured ones are not written.
                    let want = if t < tokens { cell(&a, stride, &w, steps, t, n) } else { -1 };
                    assert_eq!(got, want, "tokens={tokens} steps={steps} [{t}][{n}]");
                }
            }
        }
    }
}

#[test]
fn plane_products_sum_four_products_per_plane() {
    if !amx_int8() {
        return skip_note("AMX int8 not available");
    }
    let (tokens, stride) = (5, 292);
    let (a, w) = (bytes(tokens * stride, 1), bytes(2 * 4096, 2));
    let mut out = [Cells([[0; 16]; TILE_ROWS]); 2];
    // SAFETY: detected above; 256 bytes per token and two planes of 4 KB.
    unsafe {
        let _tiles = Tiles::configure(tokens, 16);
        plane_products(a.as_ptr().cast(), stride, [w.as_ptr().cast(), w.as_ptr().add(4096).cast()], &mut out);
    }
    for (p, out) in out.iter().enumerate() {
        for t in 0..tokens {
            for n in 0..16 {
                assert_eq!(out.0[t][n], cell(&a, stride, &w[p * 4096..], 64, t, n), "plane {p} [{t}][{n}]");
            }
        }
    }
}
