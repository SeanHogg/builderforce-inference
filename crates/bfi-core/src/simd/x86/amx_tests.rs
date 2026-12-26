//! The tile instructions against the sums they stand for.

use super::*;
use crate::skip_test;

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
        return skip_test("AMX int8 not available");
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
        return skip_test("AMX int8 not available");
    }
    let tokens = 5;
    let (a, w) = (bytes(4 * tokens * 64, 1), bytes(2 * 4096, 2));
    let mut out = [Cells([[0; 16]; TILE_ROWS]); 2];
    // SAFETY: detected above; 256 bytes per token and two planes of 4 KB.
    unsafe {
        let _tiles = Tiles::configure(tokens, 16);
        plane_products(a.as_ptr().cast(), tokens, [w.as_ptr().cast(), w.as_ptr().add(4096).cast()], &mut out);
    }
    for (p, out) in out.iter().enumerate() {
        for t in 0..tokens {
            for n in 0..16 {
                let want: i32 = (0..4).map(|q| cell(&a[q * tokens * 64..], 64, &w[p * 4096 + q * 1024..], 16, t, n)).sum();
                assert_eq!(out.0[t][n], want, "plane {p} [{t}][{n}]");
            }
        }
    }
}

/// The palette of the loaded configuration, 0 when the tiles are released.
fn palette() -> u8 {
    let mut c = Config { palette: 9, start_row: 0, reserved: [0; 14], colsb: [0; 16], rows: [0; 16] };
    // SAFETY: called where AMX was detected; it writes 64 bytes.
    unsafe { asm!("sttilecfg [{}]", in(reg) &mut c, options(nostack, preserves_flags)) };
    c.palette
}

#[test]
fn a_calls_tiles_are_released_after_it_and_by_a_panic_too() {
    if !amx_int8() {
        return skip_test("AMX int8 not available");
    }
    // SAFETY (both): detected above, shapes in range.
    let tiles = unsafe { Tiles::configure(16, 8) };
    assert_eq!(palette(), 1);
    drop(tiles);
    assert_eq!(palette(), 0);
    let caught = std::panic::catch_unwind(|| {
        let _tiles = unsafe { Tiles::configure(5, 16) };
        assert_eq!(palette(), 1);
        panic!("inside a call");
    });
    assert!(caught.is_err());
    assert_eq!(palette(), 0);
}
