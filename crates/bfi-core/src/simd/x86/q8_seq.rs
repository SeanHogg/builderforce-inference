//! The `Q8_0` one-token kernel that reads one weight row after another: [`STEP`] blocks of
//! ONE row per step, their exact totals reduced in one `hadd` tree, then folded block by
//! block.
//!
//! The 8-row pass (`super::decode_rows`) shares its reduction across rows, at the price of
//! eight streams one row apart. Here the same tree reduces eight consecutive blocks, so the
//! weights are one sequential stream and the reduction costs the same per block.
//!
//! Integers: `u = w ⊕ 0x80 = w + 128` as u8, so a block's `vpdpbusd` total is
//! `Σ w·y + 128·Σ y`, exact in i32; `128·Σ y` comes from the call's activation sums
//! (`decode_rows::act_sums`). For activations in `±127` (all the quantizer produces) that is
//! the 1-row tile's integer, and the fold is the tile's own scalar
//! `acc = fma(d_w · d_y, Σ, acc)` in block order, so the results are the tile's bit for bit.

use core::arch::x86_64::*;

use super::decode_rows::row_totals;
use super::load32;
use super::q8::hsum_i32;
use super::vnni::{Dpbusd, Evex};
use crate::simd::act::BlockQ8_0;
use crate::simd::ahead::{Ahead, Hint, Off};
use crate::simd::decode_rows::{pack_scales, DecodeActs, DecodeRows, Q8_0_SEQ};
use bfi_gguf::BLOCK_Q8_0_BYTES;

/// Blocks reduced together (one per i32 lane).
const STEP: usize = 8;

/// The AVX-512 VNNI entry.
///
/// # Safety
///
/// Install it only in a table selected after `vnni::avx512_vnni()` held.
pub(super) const unsafe fn entry() -> DecodeRows {
    DecodeRows { format: &Q8_0_SEQ, rows, rows_ahead }
}

fn rows(w: &[u8], acts: &DecodeActs<'_>, out: &mut [f32]) {
    run(w, acts, Off, out)
}

fn rows_ahead(w: &[u8], acts: &DecodeActs<'_>, end: *const u8, out: &mut [f32]) {
    // One stream: the bytes after a step are the next step's, so the hints start at the
    // step itself (plus the lead).
    run(w, acts, Ahead::new(w.as_ptr(), 0, STEP * BLOCK_Q8_0_BYTES, end), out)
}

fn run<H: Hint>(w: &[u8], acts: &DecodeActs<'_>, hint: H, out: &mut [f32]) {
    if out.is_empty() {
        return;
    }
    let rb = w.len() / out.len();
    let nb = rb / BLOCK_Q8_0_BYTES;
    assert!(
        w.len() == out.len() * rb && rb == nb * BLOCK_Q8_0_BYTES && acts.q8_0.len() >= nb && acts.q8_0_sums.len() >= nb,
        "q8_0 rows shape: {} B for {} rows, {} act blocks, {} sums",
        w.len(),
        out.len(),
        acts.q8_0.len(),
        acts.q8_0_sums.len()
    );
    // SAFETY: the table holding the entry is installed only after detection; the shape is
    // checked above.
    unsafe { rows_evex(w, rb, &acts.q8_0[..nb], &acts.q8_0_sums[..nb], hint, out) }
}

/// SAFETY (caller): `vnni::avx512_vnni()` held; every row is `rb = xs.len()` blocks, and
/// `ysum.len() == xs.len()`.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn rows_evex<H: Hint>(w: &[u8], rb: usize, xs: &[BlockQ8_0], ysum: &[i32], hint: H, out: &mut [f32]) {
    let nb = xs.len();
    // SAFETY (whole body): the features are on; block `b < nb` is inside its row and `xs`.
    unsafe {
        let flip = _mm256_set1_epi8(i8::MIN);
        let zero = _mm256_setzero_si256();
        for (r, (row, o)) in w.chunks_exact(rb).zip(out).enumerate() {
            let mut acc = 0.0f32;
            let mut b = 0;
            while b + STEP <= nb {
                let p: [*const u8; STEP] = core::array::from_fn(|k| row.as_ptr().add((b + k) * BLOCK_Q8_0_BYTES));
                hint.fetch(r * rb + b * BLOCK_Q8_0_BYTES, STEP * BLOCK_Q8_0_BYTES);
                // Block b + k's lanes `Σ (w + 128)·y`. A macro: the intrinsics must inline
                // into this body.
                macro_rules! d {
                    ($k:expr) => {
                        Evex::dpbusd(
                            zero,
                            _mm256_xor_si256(load32(p[$k].add(2)), flip),
                            load32(xs.get_unchecked(b + $k).qs.as_ptr().cast()),
                        )
                    };
                }
                let offset = _mm256_slli_epi32::<7>(load32(ysum.as_ptr().add(b).cast()));
                let v = _mm256_cvtepi32_ps(_mm256_sub_epi32(row_totals!(d), offset));
                let (lo, hi) = pack_scales(&p, 0);
                let dw = _mm256_cvtph_ps(_mm_set_epi64x(hi as i64, lo as i64));
                let (mut vs, mut ds) = ([0.0f32; STEP], [0.0f32; STEP]);
                _mm256_storeu_ps(vs.as_mut_ptr(), v);
                _mm256_storeu_ps(ds.as_mut_ptr(), dw);
                for k in 0..STEP {
                    acc = (ds[k] * xs.get_unchecked(b + k).d).mul_add(vs[k], acc);
                }
                b += STEP;
            }
            while b < nb {
                let (p, y) = (row.as_ptr().add(b * BLOCK_Q8_0_BYTES), &xs[b]);
                let t = Evex::dpbusd(zero, _mm256_xor_si256(load32(p.add(2)), flip), load32(y.qs.as_ptr().cast()));
                let v = hsum_i32(t) - 128 * ysum[b];
                acc = (super::f16_at(row, b * BLOCK_Q8_0_BYTES) * y.d).mul_add(v as f32, acc);
                b += 1;
            }
            *o = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::vnni::avx512_vnni;
    use super::*;
    use crate::simd::act::{quantize_rows, ActBlock};
    use crate::simd::decode_rows::act_sums;
    use crate::simd::decode_rows_tests::bits_of;
    use crate::simd::tests::skip_note;
    use bfi_gguf::{synthetic_blocks, synthetic_floats, TYPE_Q8_0};

    #[test]
    fn regression_the_sequential_q8_0_rows_equal_the_tile_bit_for_bit() {
        if !avx512_vnni() {
            skip_note("AVX-512 VNNI/BW/VL not detected; sequential Q8_0 test skipped");
            return;
        }
        for nb in [1, 7, 8, 9, 32, 45, 96] {
            for n in [1, 2, 9] {
                let w = synthetic_blocks(TYPE_Q8_0, n * nb, 7 + nb as u32).unwrap();
                let xs: Vec<BlockQ8_0> =
                    quantize_rows(&synthetic_floats(nb * BlockQ8_0::ELEMS, 5 + n as u32), 1, nb * BlockQ8_0::ELEMS);
                let mut sums = vec![0; nb];
                act_sums(&xs, &mut sums);
                let acts = DecodeActs { q8_0: &xs, q8_0_sums: &sums };
                let mut got = vec![f32::NAN; n];
                rows(&w, &acts, &mut got);
                let mut hinted = vec![f32::NAN; n];
                rows_ahead(&w, &acts, w.as_ptr_range().end, &mut hinted);
                assert_eq!(bits_of(&hinted), bits_of(&got), "hints change no bit");
                for (row, g) in w.chunks_exact(nb * BLOCK_Q8_0_BYTES).zip(&got) {
                    let mut t = [0.0f32];
                    super::super::tile_q8_0(row, &xs, nb, &mut t);
                    assert_eq!(g.to_bits(), t[0].to_bits(), "{nb} blocks, {n} rows");
                }
            }
        }
    }
}
