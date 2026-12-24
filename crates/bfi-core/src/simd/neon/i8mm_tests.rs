//! The `smmla` `Q8_0` decode pass equals the `sdot` pass, the `sdot` 1-row tile (the
//! prefill path) and the scalar fold bit for bit. Every test returns early on a CPU
//! without `i8mm` (or `dotprod`, which the comparisons run on).

use core::arch::aarch64::*;

use super::super::decode_rows::{Neon, Q8};
use super::super::idot::Sdot;
use super::super::q8::{codes_tile, Q8_0 as TileQ8_0};
use super::{smmla, NeonI8mm};
use crate::simd::act::{BlockQ8_0, QK8_0};
use crate::simd::decode_rows::{Pass, PASS_ROWS, Q8_0};
use bfi_gguf::{f16_to_f32, synthetic_blocks};

fn has_i8mm() -> bool {
    std::arch::is_aarch64_feature_detected!("i8mm") && std::arch::is_aarch64_feature_detected!("dotprod")
}

/// `n` random `Q8_0` blocks (every code byte random, `−128` included; random f16
/// scales), from the shared synthetic generator.
fn q8_blocks(n: usize, seed: u32) -> Vec<u8> {
    synthetic_blocks(Q8_0.type_id, n, seed).expect("Q8_0 has a synthetic generator")
}

/// `n` activation blocks with random codes (`−128` included) and scales; block 2 has a
/// zero scale.
fn acts(n: usize, seed: u32) -> Vec<BlockQ8_0> {
    q8_blocks(n, seed)
        .chunks_exact(Q8_0.block_bytes)
        .enumerate()
        .map(|(i, b)| BlockQ8_0 {
            d: if i == 2 { 0.0 } else { f16_to_f32(u16::from_le_bytes([b[0], b[1]])) },
            qs: core::array::from_fn(|k| b[2 + k] as i8),
        })
        .collect()
}

/// `P`'s pass over `rows` (`nb` blocks each) eight at a time, a short last pass
/// repeating its last row (the driver's tail rule).
/// SAFETY (caller): the CPU has `P`'s features.
unsafe fn run<P: Pass<Act = BlockQ8_0>>(rows: &[u8], nb: usize, xs: &[BlockQ8_0]) -> Vec<u32> {
    let rb = nb * Q8_0.block_bytes;
    let n = rows.len() / rb;
    let mut out = Vec::with_capacity(n);
    for r0 in (0..n).step_by(PASS_ROWS) {
        let last = (n - r0).min(PASS_ROWS) - 1;
        let pass_rows: [&[u8]; PASS_ROWS] = core::array::from_fn(|r| {
            let i = r0 + r.min(last);
            &rows[i * rb..(i + 1) * rb]
        });
        // SAFETY: the caller guarantees the features; each row is `nb` whole blocks and
        // `xs` is `nb` activation blocks.
        let got = unsafe { P::pass(&pass_rows, &[], xs) };
        out.extend(got[..=last].iter().map(|v| v.to_bits()));
    }
    out
}

/// Per row, per block in order, `acc = fma(d_w · d_y, Σ w·y, acc)`.
fn reference(rows: &[u8], nb: usize, xs: &[BlockQ8_0]) -> Vec<u32> {
    rows.chunks_exact(nb * Q8_0.block_bytes)
        .map(|row| {
            let mut acc = 0.0f32;
            for (blk, y) in row.chunks_exact(Q8_0.block_bytes).zip(xs) {
                let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let v: i32 = (0..QK8_0).map(|k| i32::from(blk[2 + k] as i8) * i32::from(y.qs[k])).sum();
                acc = (dw * y.d).mul_add(v as f32, acc);
            }
            acc.to_bits()
        })
        .collect()
}

#[test]
fn smmla_is_the_exact_two_by_two_product_of_eight_byte_rows_and_columns() {
    if !has_i8mm() {
        return;
    }
    const ROW: [i8; 8] = [-128, 127, -1, 0, 5, -77, 100, -128];
    let n: [i8; 16] = core::array::from_fn(|i| ROW[i % 8].wrapping_add((i / 8) as i8));
    let m: [i8; 16] = core::array::from_fn(|i| if i % 3 == 0 { -128 } else { 127 - i as i8 });
    let acc0 = [1, -2, 3, i32::MIN / 2];
    let want: [i32; 4] = core::array::from_fn(|l| {
        let (i, j) = (l / 2, l % 2);
        acc0[l] + (0..8).map(|k| i32::from(n[8 * i + k]) * i32::from(m[8 * j + k])).sum::<i32>()
    });
    let mut got = [0i32; 4];
    // SAFETY: `i8mm` was detected; 16-byte inputs and a 4-lane output.
    unsafe {
        let v = smmla(vld1q_s32(acc0.as_ptr()), vld1q_s8(n.as_ptr()), vld1q_s8(m.as_ptr()));
        vst1q_s32(got.as_mut_ptr(), v);
    }
    assert_eq!(got, want);
}

#[test]
fn the_i8mm_q8_0_pass_equals_the_sdot_pass_the_tile_and_the_reference_bit_for_bit() {
    if !has_i8mm() {
        return;
    }
    let mut seed = 0x5EED_u32;
    for nb in [1, 5, 40] {
        for n_rows in [1, 2, 7, 8, 9, 17, 33] {
            seed = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
            let rows = q8_blocks(n_rows * nb, seed);
            let xs = acts(nb, seed ^ 0xA5A5);
            let case = format!("{nb} blocks, {n_rows} rows");
            // SAFETY: `i8mm` and `dotprod` were detected.
            let (mmla, sdot) = unsafe { (run::<NeonI8mm>(&rows, nb, &xs), run::<Neon<Q8, Sdot>>(&rows, nb, &xs)) };
            assert_eq!(mmla, sdot, "{case}: i8mm pass vs sdot pass");
            assert_eq!(mmla, reference(&rows, nb, &xs), "{case}: i8mm pass vs reference");
            let tiled: Vec<u32> = rows
                .chunks_exact(nb * Q8_0.block_bytes)
                .map(|row| {
                    let mut y = [0.0f32];
                    // SAFETY: `dotprod` was detected.
                    unsafe { codes_tile::<TileQ8_0, Sdot, 1>(row, &xs, nb, &mut y) };
                    y[0].to_bits()
                })
                .collect();
            assert_eq!(mmla, tiled, "{case}: i8mm pass vs tile");
        }
    }
}

#[test]
fn the_i8mm_q8_0_pass_is_exact_on_extreme_codes() {
    if !has_i8mm() {
        return;
    }
    // −128 · −128 in every byte of every row and activation: the largest i32 sums.
    let nb = 3;
    let mut rows = q8_blocks(PASS_ROWS * nb, 7);
    for blk in rows.chunks_exact_mut(Q8_0.block_bytes) {
        blk[2..].fill(0x80);
    }
    let xs: Vec<BlockQ8_0> = (0..nb).map(|_| BlockQ8_0 { d: 0.5, qs: [-128; QK8_0] }).collect();
    // SAFETY: `i8mm` and `dotprod` were detected.
    let (mmla, sdot) = unsafe { (run::<NeonI8mm>(&rows, nb, &xs), run::<Neon<Q8, Sdot>>(&rows, nb, &xs)) };
    assert_eq!(mmla, sdot);
    assert_eq!(mmla, reference(&rows, nb, &xs));
}
