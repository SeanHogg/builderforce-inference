//! wasm32 SIMD128 kernels (the browser engine's CPU backend). The f32 dot and the
//! `Q1_0` row dot accumulate in four lanes and equal their [`super::lanes`] twins bit
//! for bit; `axpy` multiplies, then adds, as the scalar reference does (SIMD128 has no fused
//! multiply-add; the native tables use one, so their bits can differ from these).

use core::arch::wasm32::*;

use bfi_gguf::{f16_to_f32, lookup_type, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K};

use super::{dequant_dot, Kernels, SimdLevel, Q1_0_BLOCK_BYTES, SIGN_FLIP};

/// The K-quant rows keep the browser engine's pre-fused numerics: dequantize the whole
/// row, then one SIMD128 `dot_f32` over it (bit for bit what wasm ran before the fused
/// K-quant `vec_dot`s existed). Native tables use the fused kernels instead.
pub(super) static KERNELS: Kernels = Kernels {
    level: SimdLevel::Simd128,
    dot_f32,
    axpy,
    tiles: &[],
    rows: &[
        (TYPE_Q1_0, dot_q1_0_row),
        (TYPE_Q4_K, dequant_dot_q4_k),
        (TYPE_Q5_K, dequant_dot_q5_k),
        (TYPE_Q6_K, dequant_dot_q6_k),
    ],
    decode_rows: &[],
    decode_streams: &[],
    decode_steps: &[],
};

fn dequant_dot_q4_k(row: &[u8], x: &[f32]) -> f32 {
    dequant_dot(lookup_type(TYPE_Q4_K).expect("registered"), row, x)
}
fn dequant_dot_q5_k(row: &[u8], x: &[f32]) -> f32 {
    dequant_dot(lookup_type(TYPE_Q5_K).expect("registered"), row, x)
}
fn dequant_dot_q6_k(row: &[u8], x: &[f32]) -> f32 {
    dequant_dot(lookup_type(TYPE_Q6_K).expect("registered"), row, x)
}

#[inline(always)]
fn hsum(v: v128) -> f32 {
    (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
        + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
}

/// Unaligned 4-float load (wasm `v128.load` accepts any alignment).
#[inline(always)]
unsafe fn load(p: *const f32) -> v128 {
    v128_load(p as *const v128)
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let body = n / 4 * 4;
    let mut acc = f32x4_splat(0.0);
    let mut i = 0;
    // SAFETY: `i + 4 <= body <= n` for both slices.
    unsafe {
        while i < body {
            acc = f32x4_add(acc, f32x4_mul(load(a.as_ptr().add(i)), load(b.as_ptr().add(i))));
            i += 4;
        }
    }
    let mut s = hsum(acc);
    for j in body..n {
        s += a[j] * b[j];
    }
    s
}

pub fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
    let n = out.len().min(x.len());
    let body = n / 4 * 4;
    let wv = f32x4_splat(w);
    let mut i = 0;
    // SAFETY: `i + 4 <= body <= n` for both slices.
    unsafe {
        while i < body {
            let o = out.as_mut_ptr().add(i);
            let r = f32x4_add(load(o), f32x4_mul(wv, load(x.as_ptr().add(i))));
            v128_store(o as *mut v128, r);
            i += 4;
        }
    }
    for j in body..n {
        out[j] += w * x[j];
    }
}

pub fn dot_q1_0_row(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % Q1_0_BLOCK_BYTES, 0);
    let n_blocks = row.len() / Q1_0_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * 128, "Q1_0 row of {n_blocks} blocks needs {} activations", n_blocks * 128);
    let mut s = 0.0f32;
    for b in 0..n_blocks {
        let blk = &row[b * Q1_0_BLOCK_BYTES..(b + 1) * Q1_0_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let y = x[b * 128..].as_ptr();
        let mut lo = f32x4_splat(0.0);
        let mut hi = f32x4_splat(0.0);
        // SAFETY: the block's 128 activations are in bounds (asserted above); each
        // `SIGN_FLIP` row is 8 contiguous u32s.
        unsafe {
            for j in 0..16 {
                let flip = SIGN_FLIP[blk[2 + j] as usize].as_ptr();
                let f_lo = v128_load(flip as *const v128);
                let f_hi = v128_load(flip.add(4) as *const v128);
                lo = f32x4_add(lo, v128_xor(load(y.add(j * 8)), f_lo));
                hi = f32x4_add(hi, v128_xor(load(y.add(j * 8 + 4)), f_hi));
            }
        }
        s += hsum(f32x4_add(lo, hi)) * d;
    }
    s
}
