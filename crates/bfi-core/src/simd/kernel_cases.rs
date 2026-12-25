//! What the bit-for-bit kernel checks share: deterministic bytes, edge scales, activation
//! patterns and the exact K-quant row reference.

use super::act::BlockQ8K;
use super::tile::{k_fold, k_fold_merged};
use bfi_gguf::KUnpackFn;

/// xorshift64: deterministic test bytes.
pub(super) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn byte(&mut self) -> u8 {
        (self.next() >> 24) as u8
    }
}

/// Edge scales (f16 bits) some blocks get: zero, the smallest subnormal, `−1`, the
/// largest finite, and a small normal.
pub(super) const EDGE_SCALES: [u16; 5] = [0x0000, 0x0001, 0xBC00, 0x7BFF, 0x2E66];

/// Quantized activation bytes.
#[derive(Clone, Copy, Debug)]
pub(super) enum Acts {
    /// Any int8, `−128` included.
    Random,
    /// The quantizer's range, `−127..=127`.
    Quantized,
    Max,
    Min,
    /// `127` and `−128` interleaved.
    Extremes,
}

impl Acts {
    pub const ALL: [Acts; 5] = [Acts::Random, Acts::Quantized, Acts::Max, Acts::Min, Acts::Extremes];

    /// Whether every byte is in the quantizer's `±127` (what the sign-trick byte dots
    /// are exact on).
    pub fn quantizer_range(self) -> bool {
        matches!(self, Acts::Quantized | Acts::Max)
    }

    /// Byte `k` of activation block `i`.
    pub fn byte(self, i: usize, k: usize, rng: &mut Rng) -> i8 {
        match self {
            Acts::Random => rng.byte() as i8,
            Acts::Quantized => ((rng.next() % 255) as i16 - 127) as i8,
            Acts::Max => 127,
            Acts::Min => -128,
            Acts::Extremes => [127, -128][(i + k) % 2],
        }
    }

    /// Activation block `i`'s scale (block 2's is zero).
    pub fn scale(i: usize, rng: &mut Rng) -> f32 {
        if i == 2 { 0.0 } else { (1 + rng.next() % 4000) as f32 * 3.1e-5 }
    }
}

/// One K-quant row · one activation row as every kernel must compute it, bit for bit: per
/// super-block in order, the exact `S = Σ_j a_j·Σ u·y` and `M = Σ_j b_j·Σ y` of the
/// block's `bfi_gguf::KBlock` (`Σ y` from the codes, not the `bsums`), folded in f64 by
/// `tile::k_fold` (`merge`: `k_fold_merged` over `S + M`) and rounded to f32 once.
pub(super) fn k_reference(unpack: KUnpackFn, merge: bool, block_bytes: usize, row: &[u8], xs: &[BlockQ8K]) -> f32 {
    let mut acc = 0.0f64;
    for (blk, y) in row.chunks_exact(block_bytes).zip(xs) {
        let k = unpack(blk);
        let (mut s, mut m) = (0i32, 0i32);
        for (i, &q) in y.qs.iter().enumerate() {
            s += i32::from(k.a[i / 16]) * i32::from(k.u[i]) * i32::from(q);
            m += i32::from(k.b[i / 16]) * i32::from(q);
        }
        acc = if merge { k_fold_merged(acc, k.d, y.d, s + m) } else { k_fold(acc, k.d, k.m, y.d, s, m) };
    }
    acc as f32
}
