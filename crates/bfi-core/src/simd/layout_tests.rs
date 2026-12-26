//! Every layout keeps every bit of its rows, and the CPU's kernels over it give the 1-row
//! tile's bits.

use super::*;
use crate::simd::act::quantize_rows;
use crate::simd::{quant_dot, QuantTile};
use bfi_gguf::{synthetic_blocks, synthetic_floats, unpack_q4_k, unpack_q6_k};

const ALL: [&Layout; 3] = [&Q4_K, &Q6_K, &Q8_0];

/// Bytes that reach every bit of every field.
fn noise(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 11) as u8
        })
        .collect()
}

/// This CPU's kernels; without one the test counts as skipped.
fn kernels_or_skip() -> &'static [LayoutKernel] {
    if best().is_empty() {
        crate::skip_test("no group kernel on this CPU");
    }
    best()
}

fn group_of(l: &Layout, bytes: &[u8]) -> Vec<u8> {
    let row = bytes.len() / LAYOUT_ROWS;
    let mut out = vec![0xaa; bytes.len()];
    l.write_group(l.write, &core::array::from_fn(|r| &bytes[r * row..(r + 1) * row]), &mut out);
    out
}

#[test]
fn a_group_gives_every_row_back_byte_for_byte() {
    for l in ALL {
        for blocks in [1, 3] {
            let row = blocks * l.block_bytes;
            let bytes = noise(LAYOUT_ROWS * row, l.type_id + 7);
            let g = group_of(l, &bytes);
            assert_eq!(g.len(), bytes.len(), "the same number of bytes");
            for r in 0..LAYOUT_ROWS {
                let mut back = vec![0x55; row];
                l.read_row(&g, r, &mut back);
                assert_eq!(back, &bytes[r * row..(r + 1) * row], "type {} row {r}", l.type_id);
            }
        }
    }
}

#[test]
fn regression_this_cpus_writers_give_the_scalar_bytes() {
    // regression: the scalar writer made a load on two AVX-512 cores half as long again.
    for k in kernels_or_skip() {
        let l = k.layout;
        for seed in 0..8 {
            let row = 3 * l.block_bytes;
            let bytes = noise(LAYOUT_ROWS * row, l.type_id + 100 + seed);
            let mut got = vec![0xaa; bytes.len()];
            l.write_group(k.write, &core::array::from_fn(|r| &bytes[r * row..(r + 1) * row]), &mut got);
            assert_eq!(got, group_of(l, &bytes), "type {} seed {seed}", l.type_id);
        }
    }
}

#[test]
fn the_steps_hold_the_columns_where_the_kernels_read_them() {
    let (b4, b6) = (noise(16 * BLOCK_Q4_K_BYTES, 3), noise(16 * BLOCK_Q6_K_BYTES, 5));
    let (g4, g6) = (group_of(&Q4_K, &b4), group_of(&Q6_K, &b6));
    for r in 0..16 {
        let (k4, k6) = (unpack_q4_k(&b4[r * BLOCK_Q4_K_BYTES..][..BLOCK_Q4_K_BYTES]), unpack_q6_k(&b6[r * BLOCK_Q6_K_BYTES..][..BLOCK_Q6_K_BYTES]));
        let (at, second) = (4 * (r % 8), r / 8);
        for w in 0..256 {
            let (s, c) = (w / 4, w % 4);
            assert_eq!(g4[Q4_K_CODES + 32 * s + at + c] >> (4 * second) & 15, k4.u[w], "Q4_K row {r} weight {w}");
            let code = six(&g6[Q6_K_CODES + Q6_K_STEP * s..], r / 4, 4 * (r % 4) + c);
            assert_eq!(code, k6.u[w], "Q6_K row {r} weight {w}");
        }
    }
}

#[test]
fn a_layout_is_asked_for_by_name() {
    for (value, want) in [("", Ok(Ask::Auto)), ("auto", Ok(Ask::Auto)), (" GGUF ", Ok(Ask::Gguf)), ("Groups", Ok(Ask::Groups)), ("rows", Err("rows"))] {
        assert_eq!(ask(Some(value)), want, "{value:?}");
    }
    assert_eq!(ask(None), Ok(Ask::Auto));
}

#[test]
fn a_type_is_stored_in_groups_only_where_it_has_a_kernel() {
    for id in [TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0, bfi_gguf::TYPE_Q1_0] {
        assert!(of_type(id).is_none() || kernel_of(id).is_some(), "type {id}");
    }
}

/// Row by row on the type's 1-row tile against both group kernels, whole rows of `blocks`.
fn assert_kernel_equals_tile(k: &LayoutKernel, bytes: &[u8], case: &str) {
    assert_dot_equals_tile(k.layout, k.dot, bytes, case);
    assert_dot_equals_tile(k.layout, k.dot_ahead, bytes, &format!("{case}, hinting ahead"));
}

fn assert_dot_equals_tile(l: &Layout, dot: LayoutDot, bytes: &[u8], case: &str) {
    let row = bytes.len() / LAYOUT_ROWS;
    let n_in = row / l.block_bytes * l.block_elems;
    let g = group_of(l, bytes);
    for seed in 0..5 {
        // The largest codes too: mixed signs, then all +1 and all -1, where every product of
        // a step has one sign and an i32 sum is closest to its limit.
        let mut x = synthetic_floats(n_in, 90 + seed);
        match seed {
            2 => x.iter_mut().enumerate().for_each(|(i, v)| *v = if i % 3 == 0 { -1.0 } else { 1.0 }),
            3 => x.fill(1.0),
            4 => x.fill(-1.0),
            _ => {}
        }
        let (mut got, mut want) = ([f32::NAN; LAYOUT_ROWS], [f32::NAN; LAYOUT_ROWS]);
        let rows = bytes.chunks_exact(row).zip(want.iter_mut().map(std::slice::from_mut));
        match (dot, quant_dot(l.type_id).expect("a layout's type has a tile").tile) {
            (LayoutDot::Q8K(dot), QuantTile::Q8K(tile, _)) => {
                let y = quantize_rows::<BlockQ8K>(&x, 1, n_in);
                dot(&g, &y, &mut got);
                rows.for_each(|(r, o)| tile(r, &y, y.len(), o));
            }
            (LayoutDot::Q8_0(dot), QuantTile::Q8_0(tile, _)) => {
                let y = quantize_rows::<BlockQ8_0>(&x, 1, n_in);
                dot(&g, &y, &mut got);
                rows.for_each(|(r, o)| tile(r, &y, y.len(), o));
            }
            _ => panic!("type {}: the layout and the tile read different activations", l.type_id),
        }
        assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "type {} {case} seed {seed}", l.type_id);
    }
}

#[test]
fn regression_a_group_kernel_gives_the_one_row_tile_bits() {
    for k in kernels_or_skip() {
        let l = k.layout;
        for blocks in [1, 2, 5] {
            assert_kernel_equals_tile(k, &synthetic_blocks(l.type_id, LAYOUT_ROWS * blocks, 77).unwrap(), "synthetic");
            // Every code, scale and min at its largest: the sums a kernel must hold in i32.
            let mut full = vec![0xff; LAYOUT_ROWS * blocks * l.block_bytes];
            let d = if l.type_id == TYPE_Q6_K { 208 } else { 0 };
            for blk in full.chunks_exact_mut(l.block_bytes) {
                blk[d..d + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                if l.type_id == TYPE_Q4_K {
                    blk[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
                } else if l.type_id == TYPE_Q6_K {
                    blk[192..208].fill(0x80);
                }
            }
            assert_kernel_equals_tile(k, &full, "largest codes");
        }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn a_cpu_with_the_instructions_has_a_kernel_for_every_layout() {
    let types: Vec<u32> = best().iter().map(|k| k.layout.type_id).collect();
    let all: &[u32] = &[TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0];
    #[cfg(target_arch = "aarch64")]
    let want: &[u32] = if std::arch::is_aarch64_feature_detected!("i8mm") { all } else { &[] };
    #[cfg(target_arch = "x86_64")]
    let want: &[u32] = if std::arch::is_x86_feature_detected!("avx512vnni") { all } else { &[TYPE_Q4_K, TYPE_Q6_K] };
    assert_eq!(types, want);
}
