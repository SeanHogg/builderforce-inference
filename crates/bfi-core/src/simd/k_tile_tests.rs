//! The K-quant (`Q4_K`, `Q5_K`, `Q6_K`) tiles at width 1 (what a decode runs) against an
//! exact reference, bit for bit: the check the per-arch modules (`x86`, `neon`) run on
//! their tables.

use super::act::{ActBlock, BlockQ8K, QK_K};
use super::decode_rows_tests::bits_of;
use super::kernel_cases::{k_reference, Acts, Rng, EDGE_SCALES};
use super::decode_rows::DecodeActs;
use super::decode_step::StepKernel;
use super::{Kernels, QuantTile, TileFn};
use bfi_gguf::{
    lookup_type, synthetic_blocks, unpack_q4_k, unpack_q5_k, unpack_q6_k, KUnpackFn, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K,
};

/// A K-quant block as these checks fill and read it.
struct KFormat {
    type_id: u32,
    unpack: KUnpackFn,
    /// Byte offset of the f16 `d`.
    scale: usize,
    /// Byte offset of the f16 `dmin`; `None` folds `S + M` as one integer.
    min: Option<usize>,
}

const FORMATS: [KFormat; 3] = [
    KFormat { type_id: TYPE_Q4_K, unpack: unpack_q4_k, scale: 0, min: Some(2) },
    KFormat { type_id: TYPE_Q5_K, unpack: unpack_q5_k, scale: 0, min: Some(2) },
    KFormat { type_id: TYPE_Q6_K, unpack: unpack_q6_k, scale: 208, min: None },
];

impl KFormat {
    fn ty(&self) -> &'static bfi_gguf::GgmlType {
        lookup_type(self.type_id).expect("a registered type")
    }
}

/// Super-blocks per row.
const BLOCK_COUNTS: [usize; 3] = [1, 3, 8];

/// Rows per case.
const ROWS: usize = 9;

/// The code and scale bytes of a block (everything but its f16 `d` / `dmin`).
#[derive(Clone, Copy, Debug)]
enum Codes {
    /// Any byte: random codes, 6-bit scales and mins (`Q4_K`), signed scales (`Q6_K`).
    Random,
    /// Every byte `0xFF`: the largest codes, scales and mins (`Q6_K`: scale `−1`).
    Max,
    Zero,
}

/// A random finite f16: positive or negative, magnitude below 2.
fn f16_bits(rng: &mut Rng) -> u16 {
    let v = rng.next();
    (v as u16 & 0x3FFF) | (((v >> 20) as u16 & 1) << 15)
}

/// `n` blocks of `fmt`: synthetic, then every code / scale byte from `codes`, the f16
/// scales random (every 7th block's `d` an edge value).
fn blocks(fmt: &KFormat, n: usize, codes: Codes, rng: &mut Rng) -> Vec<u8> {
    let mut r = synthetic_blocks(fmt.type_id, n, rng.next() as u32).unwrap();
    for (j, blk) in r.chunks_exact_mut(fmt.ty().block_bytes).enumerate() {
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
            y.d = Acts::scale(i, rng);
            for (k, q) in y.qs.iter_mut().enumerate() {
                *q = mode.byte(i, k, rng);
            }
            for (s, q) in y.bsums.iter_mut().zip(y.qs.chunks_exact(16)) {
                *s = q.iter().map(|&v| i16::from(v)).sum();
            }
            y
        })
        .collect()
}

/// Each row of `rows` · `xs` through the exact reference ([`k_reference`]).
fn reference(fmt: &KFormat, rows: &[u8], xs: &[BlockQ8K], out: &mut [f32]) {
    let rb = rows.len() / out.len();
    for (o, row) in out.iter_mut().zip(rows.chunks_exact(rb)) {
        *o = k_reference(fmt.unpack, fmt.min.is_none(), fmt.ty().block_bytes, row, xs);
    }
}

/// `k`'s `Q4_K`, `Q5_K` and `Q6_K` tiles at width 1, and its streams of those types
/// (`Kernels::decode_streams`), equal [`reference`] bit for bit, on
/// random and edge blocks (random / maximal / zero codes, scales and mins; edge f16
/// scales; `±127` / `−128` activations) over several super-block counts.
pub(super) fn assert_k_tiles_match_reference(k: &Kernels) {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for fmt in &FORMATS {
        let (name, ty) = (k.level.name(), fmt.ty());
        let tile: TileFn<BlockQ8K> = match k.tiles.iter().find(|q| q.type_id == fmt.type_id).map(|q| q.tile) {
            Some(QuantTile::Q8K(tile, _)) => tile,
            _ => panic!("{name}: {} has no Q8_K tile", ty.name),
        };
        for codes in [Codes::Random, Codes::Max, Codes::Zero] {
            for mode in Acts::ALL {
                for nb in BLOCK_COUNTS {
                    let w = blocks(fmt, ROWS * nb, codes, &mut rng);
                    // One block of padding past the row's own: the tile reads only its own.
                    let xs = acts(nb + 1, mode, &mut rng);
                    let mut want = [0.0f32; ROWS];
                    reference(fmt, &w, &xs[..nb], &mut want);
                    let mut got = [f32::NAN; ROWS];
                    for (row, y) in w.chunks_exact(nb * ty.block_bytes).zip(got.chunks_mut(1)) {
                        tile(row, &xs, xs.len(), y);
                    }
                    assert_eq!(bits_of(&got), bits_of(&want), "{name} {}: {codes:?} codes, {mode:?} acts, {nb} blocks", ty.name);
                    let acts = DecodeActs { q8k: &xs[..nb], q8_0: &[], q8_0_sums: &[] };
                    for (_, step, kernel) in k.decode_streams.iter().filter(|s| s.0 == fmt.type_id) {
                        got.fill(f32::NAN);
                        match *kernel {
                            StepKernel::Rows { rows, .. } => rows(&w, &acts, &mut got),
                            StepKernel::RowsAhead { rows, .. } => rows(&w, &acts, w.as_ptr_range().end, &mut got),
                            StepKernel::Tile { .. } => panic!("{name} {}: {step:?} is a tile", ty.name),
                        }
                        assert_eq!(bits_of(&got), bits_of(&want), "{name} {}: {step:?}, {codes:?} codes, {mode:?} acts, {nb} blocks", ty.name);
                    }
                }
            }
        }
    }
}

#[test]
fn the_k_quant_formats_decode_on_their_tiles() {
    // regression: the K-quants ran an 8-row decode pass that measured slower than the
    // 1-row tile (where: `simd::decode_rows`), so no table registers one.
    for fmt in &FORMATS {
        assert!(super::decode_rows(fmt.type_id).is_none(), "{} has a multi-row decode entry", fmt.ty().name);
    }
}

#[test]
fn the_reference_is_the_dequantized_dot_to_float_rounding() {
    // The bit-exact reference against the registry `vec_dot` over the dequantized
    // activations: the same sum, up to f32 rounding of the registry's float path.
    let mut rng = Rng(0x0BAD_5EED_1234_5678);
    for fmt in &FORMATS {
        assert_reference_is_the_dequantized_dot(fmt, &mut rng);
    }
}

/// [`reference`] of `fmt` against the registry `vec_dot` over the dequantized
/// activations, to f32 rounding of the registry's float path.
fn assert_reference_is_the_dequantized_dot(fmt: &KFormat, rng: &mut Rng) {
    let ty = fmt.ty();
    let vd = ty.vec_dot.unwrap();
    for nb in BLOCK_COUNTS {
        let w = blocks(fmt, nb, Codes::Random, rng);
        let xs = acts(nb, Acts::Quantized, rng);
        let mut got = [0.0f32];
        reference(fmt, &w, &xs, &mut got);
        let (mut want, mut mag) = (0.0f64, 0.0f64);
        for (blk, y) in w.chunks_exact(fmt.ty().block_bytes).zip(&xs) {
            let yf: Vec<f32> = y.qs.iter().map(|&q| y.d * f32::from(q)).collect();
            want += f64::from(vd(blk, &yf));
            let mut wf = vec![0.0f32; QK_K];
            bfi_gguf::dequant_tensor(ty, blk, &mut wf).unwrap();
            mag += wf.iter().zip(&yf).map(|(a, b)| f64::from((a * b).abs())).sum::<f64>();
        }
        let err = (f64::from(got[0]) - want).abs();
        assert!(err <= 1e-4 * mag + 1e-30, "{} {nb} blocks: {} vs {want} (Σ|w·y| {mag})", ty.name, got[0]);
    }
}
