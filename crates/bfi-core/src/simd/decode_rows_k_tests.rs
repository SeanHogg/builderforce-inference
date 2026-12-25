//! The K-quant (`Q4_K`, `Q5_K`, `Q6_K`) decode-rows checks: the shared "decode rows vs scalar
//! reference and vs the 1-row tile" check the per-arch modules ([`crate::simd`]'s
//! `x86`, `neon`) run on their tables, plus the formats' registry data and the driver
//! over `Q8_K` activations.

use super::super::act::{ActBlock, BlockQ8K, QK8_0, QK_K};
use super::super::decode_rows::{drive, DecodeActs, Format, PASS_ROWS, Q1_0, Q4_K, Q5_K, Q6_K, Q8_0};
use super::super::tile::{k_fold, k_fold_merged};
use super::super::{Kernels, QuantTile, TileFn};
use super::{bits_of, Rng};
use bfi_gguf::{
    lookup_type, synthetic_blocks, unpack_q4_k, unpack_q5_k, unpack_q6_k, KUnpackFn, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K,
};

/// Row counts around the pass width (tails).
const ROW_COUNTS: [usize; 7] = [1, 2, 7, PASS_ROWS, PASS_ROWS + 1, 17, 33];

/// Super-blocks per row.
const BLOCK_COUNTS: [usize; 3] = [1, 3, 8];

/// Edge f16 scales some blocks get: zero, the smallest subnormal, `−1`, the largest
/// finite, and a small normal.
const EDGE_SCALES: [u16; 5] = [0x0000, 0x0001, 0xBC00, 0x7BFF, 0x2E66];

/// The code and scale bytes of a block (everything but its f16 `d` / `dmin`).
#[derive(Clone, Copy, Debug)]
enum Codes {
    /// Any byte: random codes, 6-bit scales and mins (`Q4_K`), signed scales (`Q6_K`).
    Random,
    /// Every byte `0xFF`: the largest codes, scales and mins (`Q6_K`: scale `−1`).
    Max,
    Zero,
}

/// `Q8_K` activation bytes.
#[derive(Clone, Copy, Debug)]
enum Acts {
    /// Any int8, `−128` included.
    Random,
    /// The quantizer's range, `−127..=127`.
    Quantized,
    Max,
    Min,
    /// `127` and `−128` interleaved.
    Extremes,
}

fn unpack_of(fmt: &Format) -> KUnpackFn {
    match fmt.type_id {
        TYPE_Q4_K => unpack_q4_k,
        TYPE_Q5_K => unpack_q5_k,
        TYPE_Q6_K => unpack_q6_k,
        id => panic!("no K unpack for type {id}"),
    }
}

/// A random finite f16: positive or negative, magnitude below 2.
fn f16_bits(rng: &mut Rng) -> u16 {
    let v = rng.next();
    (v as u16 & 0x3FFF) | (((v >> 20) as u16 & 1) << 15)
}

/// `n` blocks of `fmt`: synthetic, then every code / scale byte from `codes`, the f16
/// scales random (every 7th block's `d` an edge value).
fn blocks(fmt: &Format, n: usize, codes: Codes, rng: &mut Rng) -> Vec<u8> {
    let mut r = synthetic_blocks(fmt.type_id, n, rng.next() as u32).unwrap();
    for (j, blk) in r.chunks_exact_mut(fmt.block_bytes).enumerate() {
        for b in blk.iter_mut() {
            *b = match codes {
                Codes::Random => rng.byte(),
                Codes::Max => 0xFF,
                Codes::Zero => 0,
            };
        }
        let d = if j % 7 == 3 { EDGE_SCALES[j % EDGE_SCALES.len()] } else { f16_bits(rng) };
        blk[fmt.scale..fmt.scale + 2].copy_from_slice(&d.to_le_bytes());
        if let Some(m) = fmt.min {
            blk[m..m + 2].copy_from_slice(&f16_bits(rng).to_le_bytes());
        }
    }
    r
}

/// `n` `Q8_K` activation blocks with consistent `bsums` (one zero-scale block when `n > 2`).
fn acts(n: usize, mode: Acts, rng: &mut Rng) -> Vec<BlockQ8K> {
    (0..n)
        .map(|i| {
            let mut y = BlockQ8K::ZERO;
            y.d = if i == 2 { 0.0 } else { (1 + rng.next() % 4000) as f32 * 3.1e-5 };
            for (k, q) in y.qs.iter_mut().enumerate() {
                *q = match mode {
                    Acts::Random => rng.byte() as i8,
                    Acts::Quantized => ((rng.next() % 255) as i16 - 127) as i8,
                    Acts::Max => 127,
                    Acts::Min => -128,
                    Acts::Extremes => [127, -128][(i + k) % 2],
                };
            }
            for (s, q) in y.bsums.iter_mut().zip(y.qs.chunks_exact(16)) {
                *s = q.iter().map(|&v| i16::from(v)).sum();
            }
            y
        })
        .collect()
}

/// The portable reference every ISA's pass of `fmt` must equal bit for bit: per row,
/// per super-block in order, the exact `S = Σ_j a_j·Σ u·y` and `M = Σ_j b_j·Σ y` of the
/// block's `bfi_gguf::KBlock` (`Σ y` from the codes, not the `bsums`), folded in f64 by
/// `tile::k_fold` (`k_fold_merged` over `S + M` for a format without mins) and rounded
/// to f32 once.
fn reference(fmt: &Format, rows: &[u8], xs: &[BlockQ8K], out: &mut [f32]) {
    let unpack = unpack_of(fmt);
    let rb = rows.len() / out.len();
    for (o, row) in out.iter_mut().zip(rows.chunks_exact(rb)) {
        let mut acc = 0.0f64;
        for (blk, y) in row.chunks_exact(fmt.block_bytes).zip(xs) {
            let k = unpack(blk);
            let sub = |j: usize, w: &dyn Fn(usize) -> i32| -> i32 {
                (16 * j..16 * j + 16).map(|i| w(i) * i32::from(y.qs[i])).sum()
            };
            let s: i32 = (0..QK_K / 16).map(|j| i32::from(k.a[j]) * sub(j, &|i| i32::from(k.u[i]))).sum();
            let m: i32 = (0..QK_K / 16).map(|j| i32::from(k.b[j]) * sub(j, &|_| 1)).sum();
            acc = if fmt.min.is_some() { k_fold(acc, k.d, k.m, y.d, s, m) } else { k_fold_merged(acc, k.d, y.d, s + m) };
        }
        *o = acc as f32;
    }
}

/// One case: `k`'s decode kernel of `fmt` on the rows `w` (`nb` blocks each) equals the
/// reference and `k`'s own 1-row tile at width 1 (the prefill path), bit for bit.
fn check(k: &Kernels, fmt: &Format, w: &[u8], nb: usize, xs: &[BlockQ8K], case: &str) {
    let n_rows = w.len() / (nb * fmt.block_bytes);
    let entry = k
        .decode_rows
        .iter()
        .find(|d| d.format.type_id == fmt.type_id)
        .unwrap_or_else(|| panic!("{}: no decode kernel for {}", k.level.name(), fmt.name));
    let mut got = vec![f32::NAN; n_rows];
    (entry.rows)(w, &DecodeActs { q8_0: &[], q8_0_sums: &[], q8k: xs }, &mut got);
    let mut want = vec![0.0f32; n_rows];
    reference(fmt, w, &xs[..nb], &mut want);
    assert_eq!(bits_of(&got), bits_of(&want), "{case}: decode rows vs reference");
    let tile: TileFn<BlockQ8K> = match k.tiles.iter().find(|q| q.type_id == fmt.type_id).map(|q| q.tile) {
        Some(QuantTile::Q8K(tile, _)) => tile,
        _ => panic!("{}: {} has no Q8_K tile", k.level.name(), fmt.name),
    };
    let tiled: Vec<f32> = w
        .chunks_exact(nb * fmt.block_bytes)
        .map(|row| {
            let mut y = [0.0f32];
            tile(row, xs, xs.len(), &mut y);
            y[0]
        })
        .collect();
    assert_eq!(bits_of(&got), bits_of(&tiled), "{case}: decode rows vs tile");
}

/// `k`'s `Q4_K` and `Q6_K` decode kernels equal [`reference`] and `k`'s own 1-row tile
/// at width 1 bit for bit, on random and edge blocks (random / maximal / zero codes,
/// scales and mins; edge f16 scales; `±127` / `−128` activations) over row counts
/// around the pass width (tails) and several super-block counts.
pub(in crate::simd) fn assert_k_decode_rows_match_reference(k: &Kernels) {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for fmt in [&Q4_K, &Q6_K] {
        assert_format_matches_reference(k, fmt, &mut rng);
    }
}

/// [`assert_k_decode_rows_match_reference`]'s check for `Q5_K` (`Q4_K` plus the fifth
/// bits), on the same random and edge blocks.
pub(in crate::simd) fn assert_q5_k_decode_rows_match_reference(k: &Kernels) {
    assert_format_matches_reference(k, &Q5_K, &mut Rng(0x6A09_E667_F3BC_C908));
}

/// Every case of the K-quant check for one format, its blocks and activations drawn
/// from `rng`.
fn assert_format_matches_reference(k: &Kernels, fmt: &Format, rng: &mut Rng) {
    let name = k.level.name();
    for codes in [Codes::Random, Codes::Max, Codes::Zero] {
        for mode in [Acts::Random, Acts::Quantized, Acts::Max, Acts::Min, Acts::Extremes] {
            for nb in BLOCK_COUNTS {
                for n_rows in ROW_COUNTS {
                    let w = blocks(fmt, n_rows * nb, codes, rng);
                    // One block of padding past the row's own: the kernel reads only its own.
                    let xs = acts(nb + 1, mode, rng);
                    let case = format!("{name} {}: {codes:?} codes, {mode:?} acts, {nb} blocks, {n_rows} rows", fmt.name);
                    check(k, fmt, &w, nb, &xs, &case);
                }
            }
        }
    }
}

#[test]
fn every_k_format_is_its_ggml_block() {
    for (fmt, id) in [(&Q4_K, TYPE_Q4_K), (&Q6_K, TYPE_Q6_K)] {
        let ty = lookup_type(id).unwrap();
        assert_eq!(fmt.type_id, id, "{}", fmt.name);
        assert_eq!(fmt.block_bytes, ty.block_bytes, "{}", fmt.name);
        assert_eq!((fmt.subs, fmt.act_elems), (1, QK_K), "{}: one Q8_K block per super-block", fmt.name);
        assert_eq!(fmt.subs * fmt.act_elems, ty.block_elems, "{}", fmt.name);
        assert!(fmt.codes + fmt.sub_bytes <= fmt.block_bytes && fmt.scale + 2 <= fmt.block_bytes, "{}", fmt.name);
        assert!(!fmt.sums, "{}: the mins' Σy are the activations' bsums", fmt.name);
    }
    assert_eq!((Q4_K.scale, Q4_K.min, Q4_K.codes), (0, Some(2), 16), "q4_k: d, dmin, then 12 scale bytes");
    assert_eq!((Q6_K.scale, Q6_K.min, Q6_K.codes), (208, None, 0), "q6_k: codes, 16 scales, then d");
    for fmt in [&Q1_0, &Q8_0] {
        assert_eq!((fmt.act_elems, fmt.scale, fmt.min), (QK8_0, 0, None), "{}", fmt.name);
    }
}

#[test]
fn the_reference_is_the_dequantized_dot_to_float_rounding() {
    // The bit-exact reference against the registry `vec_dot` over the dequantized
    // activations: the same sum, up to f32 rounding of the registry's float path.
    let mut rng = Rng(0x0BAD_5EED_1234_5678);
    for fmt in [&Q4_K, &Q6_K] {
        assert_reference_is_the_dequantized_dot(fmt, &mut rng);
    }
}

/// [`reference`] of `fmt` against the registry `vec_dot` over the dequantized
/// activations, to f32 rounding of the registry's float path.
fn assert_reference_is_the_dequantized_dot(fmt: &Format, rng: &mut Rng) {
    let ty = lookup_type(fmt.type_id).unwrap();
    let vd = ty.vec_dot.unwrap();
    for nb in BLOCK_COUNTS {
        let w = blocks(fmt, nb, Codes::Random, rng);
        let xs = acts(nb, Acts::Quantized, rng);
        let mut got = [0.0f32];
        reference(fmt, &w, &xs, &mut got);
        let (mut want, mut mag) = (0.0f64, 0.0f64);
        for (blk, y) in w.chunks_exact(fmt.block_bytes).zip(&xs) {
            let yf: Vec<f32> = y.qs.iter().map(|&q| y.d * f32::from(q)).collect();
            want += f64::from(vd(blk, &yf));
            let mut wf = vec![0.0f32; QK_K];
            bfi_gguf::dequant_tensor(ty, blk, &mut wf).unwrap();
            mag += wf.iter().zip(&yf).map(|(a, b)| f64::from((a * b).abs())).sum::<f64>();
        }
        let err = (f64::from(got[0]) - want).abs();
        assert!(err <= 1e-4 * mag + 1e-30, "{} {nb} blocks: {} vs {want} (Σ|w·y| {mag})", fmt.name, got[0]);
    }
}

#[test]
fn the_driver_takes_q8_k_activations_one_per_super_block() {
    // The same driver over `Q8_K`: a short last pass repeats its last row, only real rows
    // are written, and the pass sees exactly the rows' own activation blocks.
    let nb = 2;
    let rb = nb * Q4_K.block_bytes;
    for n in [1, 5, PASS_ROWS, PASS_ROWS + 3] {
        let mut w = vec![0u8; n * rb];
        for (i, row) in w.chunks_exact_mut(rb).enumerate() {
            row[0] = i as u8 + 1;
        }
        let xs = vec![BlockQ8K::ZERO; nb + 1];
        let mut out = vec![-1.0f32; n];
        drive(&Q4_K, &w, &xs, &[], &mut out, &|r, ysum, x| {
            assert_eq!((ysum.len(), x.len()), (0, nb));
            assert!(r.iter().all(|row| row.len() == rb));
            core::array::from_fn(|i| f32::from(r[i][0]))
        });
        let want: Vec<f32> = (1..=n).map(|i| i as f32).collect();
        assert_eq!(out, want, "{n} rows");
    }
}

#[test]
#[should_panic(expected = "q6_k rows shape")]
fn a_short_q8_k_activation_buffer_is_refused() {
    let w = vec![0u8; 2 * Q6_K.block_bytes];
    drive(&Q6_K, &w, &[BlockQ8K::ZERO], &[], &mut [0.0f32; 1], &|_, _, _| [0.0; PASS_ROWS]);
}

#[test]
fn the_k_quant_formats_pick_their_decode_rows_entry() {
    use super::super::{decode_rows, level, SimdLevel};
    for fmt in [&Q4_K, &Q6_K] {
        let entry = decode_rows(fmt.type_id);
        if matches!(level(), SimdLevel::Avx2Fma | SimdLevel::Neon) {
            let entry = entry.unwrap_or_else(|| panic!("{} has no {} decode rows", level().name(), fmt.name));
            assert_eq!(entry.format.name, fmt.name, "the {} entry is the format's", fmt.name);
        } else {
            assert!(entry.is_none(), "{}: the {} table keeps the existing path", fmt.name, level().name());
        }
    }
}

#[test]
fn q5_k_is_its_ggml_block_and_picks_its_decode_rows_entry() {
    use super::super::{decode_rows, level, SimdLevel};
    let ty = lookup_type(TYPE_Q5_K).unwrap();
    assert_eq!((Q5_K.type_id, Q5_K.block_bytes), (TYPE_Q5_K, ty.block_bytes));
    assert_eq!((Q5_K.subs, Q5_K.act_elems, Q5_K.subs * Q5_K.act_elems), (1, QK_K, ty.block_elems));
    // d, dmin, 12 scale bytes, then the codes: 32 `qh` bytes and 128 `qs` to the end.
    assert_eq!((Q5_K.scale, Q5_K.min, Q5_K.codes), (0, Some(2), 16));
    assert_eq!(Q5_K.codes + Q5_K.sub_bytes, Q5_K.block_bytes, "the codes fill the block");
    assert!(!Q5_K.sums);
    let entry = decode_rows(TYPE_Q5_K);
    if matches!(level(), SimdLevel::Avx2Fma | SimdLevel::Neon) {
        assert_eq!(entry.expect("q5_k decode rows").format.name, "q5_k");
    } else {
        assert!(entry.is_none(), "the {} table keeps the existing path", level().name());
    }
}

#[test]
fn the_q5_k_reference_is_the_dequantized_dot_to_float_rounding() {
    assert_reference_is_the_dequantized_dot(&Q5_K, &mut Rng(0x3C6E_F372_FE94_F82B));
}
