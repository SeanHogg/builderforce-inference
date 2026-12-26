//! The decode-rows driver's own tests (shape checks, the tail rule, the activation
//! sums, the scale packing) and the `Q1_0` / `Q8_0` references' sanity checks, split
//! from [`super`] (which keeps the shared table checks and their generators).

use super::super::act::{ActBlock, BlockQ8_0, QK8_0};
use super::super::decode_rows::{act_sums, drive, pack_scales, PASS_ROWS, Q1_0, Q8_0};
use super::super::Q1_0_BLOCK_BYTES;
use super::{q8_code, reference, reference_of, SUBS};
use bfi_gguf::{TYPE_Q1_0, TYPE_Q8_0};

#[test]
fn every_format_is_its_ggml_block() {
    for (fmt, id) in [(&Q1_0, TYPE_Q1_0), (&Q8_0, TYPE_Q8_0)] {
        let ty = bfi_gguf::lookup_type(id).unwrap();
        assert_eq!(fmt.type_id, id, "{}", fmt.name);
        assert_eq!(fmt.block_bytes, ty.block_bytes, "{}", fmt.name);
        assert_eq!(fmt.subs * QK8_0, ty.block_elems, "{}", fmt.name);
        assert_eq!(fmt.codes + fmt.subs * fmt.sub_bytes, fmt.block_bytes, "{}: codes fill the block", fmt.name);
    }
    const { assert!(Q1_0.sums && !Q8_0.sums, "only Q1_0 reads the activation sums") };
}

#[test]
fn the_scale_packing_holds_each_rows_f16_bits_in_row_order() {
    // Eight rows of three Q8_0 blocks; block 1's scale of row r gets distinct edge bits
    // (one odd byte offset into a row buffer, so the reads are unaligned).
    let bits: [u16; PASS_ROWS] = [0x0000, 0x0001, 0xBC00, 0x7BFF, 0x2E66, 0x8000, 0x3C00, 0xFBFF];
    let rb = 3 * Q8_0.block_bytes;
    let mut buf = vec![0xA5u8; 1 + PASS_ROWS * rb];
    let off = Q8_0.block_bytes;
    for (r, &h) in bits.iter().enumerate() {
        buf[1 + r * rb + off..][..2].copy_from_slice(&h.to_le_bytes());
    }
    let ptr: [*const u8; PASS_ROWS] = core::array::from_fn(|r| buf[1 + r * rb..].as_ptr());
    // SAFETY: every row holds its 2 scale bytes at `off`.
    let (lo, hi) = unsafe { pack_scales(&ptr, off) };
    for (r, &h) in bits.iter().enumerate() {
        let word = if r < 4 { lo } else { hi };
        let got = (word >> (16 * (r % 4))) as u16;
        let scalar = u16::from_le_bytes([buf[1 + r * rb + off], buf[2 + r * rb + off]]);
        assert_eq!((got, scalar), (h, h), "row {r}");
        assert_eq!(bfi_gguf::f16_to_f32(got).to_bits(), bfi_gguf::f16_to_f32(scalar).to_bits(), "row {r}");
    }
}

#[test]
fn the_driver_runs_full_passes_and_keeps_only_the_real_rows() {
    // A fake pass that answers each slot with its row's first scale byte: a short last
    // pass repeats its last row in the spare slots, and only the real rows are written.
    let nb = 2;
    let rb = nb * Q1_0_BLOCK_BYTES;
    for n in [1, 5, PASS_ROWS, PASS_ROWS + 3, 3 * PASS_ROWS - 1] {
        let mut w = vec![0u8; n * rb];
        for (i, row) in w.chunks_exact_mut(rb).enumerate() {
            row[0] = i as u8 + 1;
        }
        // One spare block and sum past the rows' own: the pass sees only the rows' own.
        let xs = vec![BlockQ8_0::ZERO; nb * SUBS + 1];
        let ysum = vec![0i32; nb * SUBS + 1];
        let mut out = vec![-1.0f32; n];
        drive(&Q1_0, &w, &xs, &ysum, &mut out, &|r, ysum, x| {
            assert_eq!((ysum.len(), x.len()), (nb * SUBS, nb * SUBS));
            assert!(r.iter().all(|row| row.len() == rb));
            core::array::from_fn(|i| f32::from(r[i][0]))
        });
        let want: Vec<f32> = (1..=n).map(|i| i as f32).collect();
        assert_eq!(out, want, "{n} rows");
    }
}

#[test]
fn the_activation_sums_reach_the_pass_unchanged() {
    let xs: Vec<BlockQ8_0> = (0..SUBS)
        .map(|i| BlockQ8_0 { d: 1.0, qs: core::array::from_fn(|k| [127, -128, i as i8, -(k as i8)][k % 4]) })
        .collect();
    let want: Vec<i32> = xs.iter().map(|b| b.qs.iter().map(|&q| i32::from(q)).sum()).collect();
    let mut ysum = vec![0i32; SUBS];
    act_sums(&xs, &mut ysum);
    assert_eq!(ysum, want, "act_sums is Σ qs per block");
    let w = vec![0u8; Q1_0_BLOCK_BYTES];
    let mut out = [0.0f32];
    drive(&Q1_0, &w, &xs, &ysum, &mut out, &|_, ysum, _| {
        assert_eq!(ysum, &want[..]);
        [0.0; PASS_ROWS]
    });
}

#[test]
fn a_format_without_sums_needs_none_and_its_pass_sees_none() {
    // `Q8_0` reads no `Σy`: an empty sums buffer is accepted and the pass gets none.
    let nb = 3;
    let w = vec![0u8; 2 * nb * Q8_0.block_bytes];
    let xs = vec![BlockQ8_0::ZERO; nb];
    let mut out = [-1.0f32; 2];
    drive(&Q8_0, &w, &xs, &[], &mut out, &|r, ysum, x| {
        assert_eq!((ysum.len(), x.len()), (0, nb));
        assert!(r.iter().all(|row| row.len() == nb * Q8_0.block_bytes));
        [7.0; PASS_ROWS]
    });
    assert_eq!(out, [7.0; 2]);
}

#[test]
#[should_panic(expected = "q1_0 rows shape")]
fn a_short_decode_activation_buffer_is_refused() {
    let w = vec![0u8; Q1_0_BLOCK_BYTES];
    let xs = vec![BlockQ8_0::ZERO; SUBS - 1];
    drive(&Q1_0, &w, &xs, &[0; SUBS], &mut [0.0f32; 1], &|_, _, _| [0.0; PASS_ROWS]);
}

#[test]
#[should_panic(expected = "q1_0 rows shape")]
fn a_short_activation_sums_buffer_is_refused() {
    let w = vec![0u8; Q1_0_BLOCK_BYTES];
    let xs = vec![BlockQ8_0::ZERO; SUBS];
    drive(&Q1_0, &w, &xs, &[0; SUBS - 1], &mut [0.0f32; 1], &|_, _, _| [0.0; PASS_ROWS]);
}

#[test]
#[should_panic(expected = "q8_0 rows shape")]
fn a_short_q8_0_activation_buffer_is_refused() {
    let w = vec![0u8; 2 * Q8_0.block_bytes];
    drive(&Q8_0, &w, &[BlockQ8_0::ZERO], &[], &mut [0.0f32; 1], &|_, _, _| [0.0; PASS_ROWS]);
}

#[test]
fn the_reference_is_the_signed_sum_of_the_bits() {
    // All bits set: w = +1, the dot is Σ y; all clear: −Σ y. One block, d_w = 1.
    let mut w = vec![0u8; Q1_0_BLOCK_BYTES];
    w[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    let block = BlockQ8_0 { d: 1.0, qs: core::array::from_fn(|k| k as i8 - 16) };
    let xs = vec![block; SUBS];
    let sum: i32 = (0..32).map(|k| k - 16).sum::<i32>() * SUBS as i32;
    let mut out = [0.0f32];
    w[2..].fill(0xFF);
    reference(&w, &xs, &mut out);
    assert_eq!(out[0], sum as f32);
    w[2..].fill(0x00);
    reference(&w, &xs, &mut out);
    assert_eq!(out[0], -sum as f32);
}

#[test]
fn the_q8_0_reference_is_the_dot_of_the_codes() {
    // d_w = 1, d_y = 1: the dot is Σ code·y, edge codes and activations included.
    let mut w = vec![0u8; Q8_0.block_bytes];
    w[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    let codes: [i8; QK8_0] = core::array::from_fn(|k| [127, -128, -1, k as i8][k % 4]);
    for (b, &c) in w[2..].iter_mut().zip(&codes) {
        *b = c as u8;
    }
    let block = BlockQ8_0 { d: 1.0, qs: core::array::from_fn(|k| [-127, 127, 5, -(k as i8)][k % 4]) };
    let want: i32 = codes.iter().zip(&block.qs).map(|(&c, &y)| i32::from(c) * i32::from(y)).sum();
    let mut out = [0.0f32];
    reference_of(&Q8_0, q8_code, &w, &[block], &mut out);
    assert_eq!(out[0], want as f32);
}
