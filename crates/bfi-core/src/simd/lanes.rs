//! Scalar twins of the wasm SIMD128 kernels: the same four-lane accumulation, in the
//! same order. The SIMD128 paths must equal these bit for bit; these must equal the
//! sequential references to float rounding.
#![cfg_attr(not(test), allow(dead_code))]

use bfi_gguf::f16_to_f32;

use super::{Q1_0_BLOCK_BYTES, SIGN_FLIP};

/// Lanes `l0..l3` reduced as `(l0 + l1) + (l2 + l3)` — `wasm::hsum`'s order.
fn hsum(l: [f32; 4]) -> f32 {
    (l[0] + l[1]) + (l[2] + l[3])
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = [0.0f32; 4];
    let body = n / 4 * 4;
    let mut i = 0;
    while i < body {
        for k in 0..4 {
            acc[k] += a[i + k] * b[i + k];
        }
        i += 4;
    }
    let mut s = hsum(acc);
    for j in body..n {
        s += a[j] * b[j];
    }
    s
}

pub fn dot_q1_0_row(row: &[u8], x: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (b, blk) in row.chunks_exact(Q1_0_BLOCK_BYTES).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let y = &x[b * 128..b * 128 + 128];
        let mut lo = [0.0f32; 4];
        let mut hi = [0.0f32; 4];
        for (j, &byte) in blk[2..].iter().enumerate() {
            let flip = &SIGN_FLIP[byte as usize];
            for k in 0..4 {
                lo[k] += f32::from_bits(y[j * 8 + k].to_bits() ^ flip[k]);
                hi[k] += f32::from_bits(y[j * 8 + 4 + k].to_bits() ^ flip[4 + k]);
            }
        }
        let mut sum = [0.0f32; 4];
        for k in 0..4 {
            sum[k] = lo[k] + hi[k];
        }
        s += hsum(sum) * d;
    }
    s
}
