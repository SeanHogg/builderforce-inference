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
                let _tiles = configure(tokens, steps);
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
        let _tiles = configure(tokens, 16);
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
fn tiles_stay_loaded_in_a_hold_and_are_released_after_it() {
    if !amx_int8() {
        return skip_test("AMX int8 not available");
    }
    // SAFETY (every call): detected above, shapes in range.
    drop(unsafe { configure(3, 8) });
    assert_eq!(palette(), 0, "a call on its own gives its tiles back");
    let held = hold();
    assert_eq!(palette(), 0, "nothing is loaded before the first call");
    drop(unsafe { configure(16, 8) });
    assert_eq!((palette(), TILES.get()), (1, (1, Some((16, 8)))));
    drop(unsafe { configure(5, 16) });
    assert_eq!((palette(), TILES.get()), (1, (1, Some((5, 16)))));
    drop(held);
    assert_eq!((palette(), TILES.get()), (0, (0, None)));
}

#[test]
fn a_panic_inside_a_hold_releases_the_tiles() {
    if !amx_int8() {
        return skip_test("AMX int8 not available");
    }
    let caught = std::panic::catch_unwind(|| {
        let _task = hold();
        // SAFETY: detected above, a shape in range.
        let _call = unsafe { configure(16, 16) };
        assert_eq!(palette(), 1);
        panic!("inside a task");
    });
    assert!(caught.is_err());
    assert_eq!((palette(), TILES.get()), (0, (0, None)));
}

#[test]
fn each_thread_has_its_own_tiles() {
    if !amx_int8() {
        return skip_test("AMX int8 not available");
    }
    let _task = hold();
    // SAFETY (both): detected above, shapes in range.
    let _call = unsafe { configure(16, 16) };
    std::thread::spawn(|| {
        // Linux starts a thread with its creator's tile configuration (`fpu_clone` copies all
        // but the tile data), so the palette here is not always 0. No kernel counts on it:
        // both that use tiles load their shape first, since `TILES` starts empty on every
        // thread, and the last holder's drop releases it, which is each task's end.
        println!("a thread started inside a hold has palette {}", palette());
        assert_eq!(TILES.get(), (0, None));
        drop(unsafe { configure(2, 8) });
        assert_eq!((palette(), TILES.get()), (0, (0, None)));
    })
    .join()
    .unwrap();
    assert_eq!((palette(), TILES.get()), (1, (2, Some((16, 16)))));
}
