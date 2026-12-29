//! In-shader unpacking of GGUF bytes stored as little-endian `u32` words.
//!
//! GGUF blocks are not 4-byte aligned (`Q1_0` = 18 B, `Q8_0` = 34 B), and WGSL
//! has no byte loads or `f16` without the optional `shader-f16` feature, so both
//! are done with integer ops here.

use cubecl::prelude::*;

/// Byte `off` of a word array (little-endian).
#[cube]
pub fn byte_at(w: &Array<u32>, off: u32) -> u32 {
    let word = w[usize::cast_from(off / 4u32)];
    (word >> ((off % 4u32) * 8u32)) & 255u32
}

/// IEEE binary16 bits → f32 (subnormals kept; inf/NaN are not produced by GGUF scales).
#[cube]
pub fn half_to_f32(h: u32) -> f32 {
    let exp = (h >> 10u32) & 31u32;
    let mant = h & 1023u32;
    // Subnormal / zero by default; normal numbers rebuild the f32 bit pattern.
    let mut out = f32::cast_from(mant) * 0.000_000_059_604_645f32;
    if exp != 0u32 {
        let bits = ((exp + 112u32) << 23u32) | (mant << 13u32);
        out = f32::reinterpret(bits);
    }
    if ((h >> 15u32) & 1u32) == 1u32 {
        out = 0.0f32 - out;
    }
    out
}

/// f32 → IEEE binary16 bits (round to nearest on the dropped mantissa bit,
/// overflow saturates to the largest finite half, tiny values flush through
/// subnormals to zero). Used to pack the f16 KV cache without `shader-f16`.
#[cube]
pub fn f32_to_half(x: f32) -> u32 {
    let bits = u32::reinterpret(x);
    let sign = (bits >> 16u32) & 32768u32;
    let exp = (bits >> 23u32) & 255u32;
    let mant = bits & 8_388_607u32;
    let mut h = sign;
    if exp >= 143u32 {
        h = sign | 31743u32;
    } else if exp >= 113u32 {
        let mut v = (((exp - 112u32) << 10u32) | (mant >> 13u32)) + ((mant >> 12u32) & 1u32);
        if v > 31743u32 {
            v = 31743u32;
        }
        h = sign | v;
    } else if exp >= 103u32 {
        h = sign | ((mant | 8_388_608u32) >> (126u32 - exp));
    }
    h
}

/// Little-endian f16 starting at byte `off`.
#[cube]
pub fn half_at(w: &Array<u32>, off: u32) -> f32 {
    half_to_f32(byte_at(w, off) | (byte_at(w, off + 1u32) << 8u32))
}

/// F32 element `idx`.
#[cube]
pub fn weight_f32(w: &Array<u32>, idx: u32) -> f32 {
    f32::reinterpret(w[usize::cast_from(idx)])
}

/// F16 element `idx` (two per word).
#[cube]
pub fn weight_f16(w: &Array<u32>, idx: u32) -> f32 {
    let word = w[usize::cast_from(idx / 2u32)];
    half_to_f32((word >> ((idx % 2u32) * 16u32)) & 65535u32)
}

/// A weight format read element by element from its packed words: element `(row, e)`
/// of a matrix with rows of `n_in` weights. Kernels are generic over it, so each format
/// monomorphizes to the read it had inline.
#[cube]
pub trait PackedRead: 'static + Send + Sync {
    fn at(w: &Array<u32>, row: u32, e: u32, n_in: u32) -> f32;
}

/// A flat-array format (the KV cache, F32/F16 weights): element `idx` of the words.
#[cube]
pub trait FlatRead: 'static + Send + Sync {
    fn flat(w: &Array<u32>, idx: u32) -> f32;
}

/// `F32` words ([`weight_f32`]).
pub struct F32Words;
/// `F16` words, two halves per word ([`weight_f16`]).
pub struct F16Words;
/// `Q8_0` blocks ([`weight_q8_0`]).
pub struct Q8_0Words;
/// `Q1_0` blocks ([`weight_q1_0`]).
pub struct Q1_0Words;

#[cube]
impl FlatRead for F32Words {
    fn flat(w: &Array<u32>, idx: u32) -> f32 {
        weight_f32(w, idx)
    }
}

#[cube]
impl FlatRead for F16Words {
    fn flat(w: &Array<u32>, idx: u32) -> f32 {
        weight_f16(w, idx)
    }
}

#[cube]
impl PackedRead for F32Words {
    fn at(w: &Array<u32>, row: u32, e: u32, n_in: u32) -> f32 {
        weight_f32(w, row * n_in + e)
    }
}

#[cube]
impl PackedRead for F16Words {
    fn at(w: &Array<u32>, row: u32, e: u32, n_in: u32) -> f32 {
        weight_f16(w, row * n_in + e)
    }
}

#[cube]
impl PackedRead for Q8_0Words {
    fn at(w: &Array<u32>, row: u32, e: u32, n_in: u32) -> f32 {
        weight_q8_0(w, row, e, n_in)
    }
}

#[cube]
impl PackedRead for Q1_0Words {
    fn at(w: &Array<u32>, row: u32, e: u32, n_in: u32) -> f32 {
        weight_q1_0(w, row, e, n_in)
    }
}

// Native K-quant reads mirror bfi-gguf's dequant_q4_k and dequant_q6_k.
// GGML block layouts (MIT, Copyright (c) 2023-2026 The ggml authors),
// see THIRD_PARTY_NOTICES. Offsets count bytes, including half-word starts
// for every other 210-byte Q6_K block.
#[cfg(not(target_family = "wasm"))]
pub struct Q4KWords;
#[cfg(not(target_family = "wasm"))]
pub struct Q6KWords;

/// Native one-token dot product for one of 64 lanes. K-quant rows contain
/// complete 256-weight blocks (checked on upload). Each lane accumulates its
/// four terms per block at offsets u, u+64, u+128, u+192, as in tiled prefill.
#[cfg(not(target_family = "wasm"))]
#[cube]
pub trait DecodeLane: 'static + Send + Sync {
    fn dot(w: &Array<u32>, x: &Array<f32>, row: u32, n_in: u32) -> f32;
}

// a and b hold scale and minimum bits in their low byte. The first four
// groups use the low six bits. The last four join the top two with a nibble.
#[cfg(not(target_family = "wasm"))]
#[cube]
fn q4_lower(d: f32, m: f32, a: u32, b: u32, q: u32) -> f32 {
    let scale = d * f32::cast_from(a & 63u32);
    let min = m * f32::cast_from(b & 63u32);
    scale * f32::cast_from(q & 15u32) - min
}

#[cfg(not(target_family = "wasm"))]
#[cube]
fn q4_upper(d: f32, m: f32, a: u32, b: u32, c: u32, q: u32) -> f32 {
    let scale = (c & 15u32) | ((a >> 2u32) & 48u32);
    let min = ((c >> 4u32) & 15u32) | ((b >> 2u32) & 48u32);
    q4_lower(d, m, scale, min, q)
}

#[cfg(not(target_family = "wasm"))]
#[cube]
impl PackedRead for Q4KWords {
    fn at(w: &Array<u32>, row: u32, e: u32, n_in: u32) -> f32 {
        let base = (row * (n_in / 256u32) + e / 256u32) * 144u32;
        let j = (e / 32u32) % 8u32;
        let a = byte_at(w, base + 4u32 + j % 4u32);
        let b = byte_at(w, base + 8u32 + j % 4u32);
        let packed = byte_at(w, base + 16u32 + (j / 2u32) * 32u32 + e % 32u32);
        let q = packed >> ((j % 2u32) * 4u32);
        let d = half_at(w, base);
        let m = half_at(w, base + 2u32);
        let mut value = 0.0f32;
        if j < 4u32 {
            value = q4_lower(d, m, a, b, q);
        } else {
            value = q4_upper(d, m, a, b, byte_at(w, base + 8u32 + j), q);
        }
        value
    }
}

#[cfg(not(target_family = "wasm"))]
#[cube]
impl DecodeLane for Q4KWords {
    fn dot(w: &Array<u32>, x: &Array<f32>, row: u32, n_in: u32) -> f32 {
        let u = UNIT_POS;
        let nibble = (u / 32u32) * 4u32;
        let shift = (u / 32u32) * 8u32;
        let blocks = n_in / 256u32;
        let mut acc = 0.0f32;
        for k in 0..blocks {
            // 144 bytes per block, always word-aligned. The two half-warps
            // take even and odd groups respectively from the same header.
            let start = (row * blocks + k) * 36u32;
            let i = usize::cast_from(start);
            let dm = w[i];
            let d = half_to_f32(dm & 65535u32);
            let m = half_to_f32(dm >> 16u32);
            let a = w[i + 1] >> shift;
            let b = w[i + 2] >> shift;
            let c = w[i + 3] >> shift;
            let q = start * 4u32 + 16u32 + u % 32u32;
            let e = usize::cast_from(k * 256u32 + u);
            acc += q4_lower(d, m, a, b, byte_at(w, q) >> nibble) * x[e];
            acc += q4_lower(d, m, a >> 16u32, b >> 16u32, byte_at(w, q + 32u32) >> nibble) * x[e + 64];
            acc += q4_upper(d, m, a, b, c, byte_at(w, q + 64u32) >> nibble) * x[e + 128];
            acc += q4_upper(d, m, a >> 16u32, b >> 16u32, c >> 16u32, byte_at(w, q + 96u32) >> nibble) * x[e + 192];
        }
        acc
    }
}

#[cfg(not(target_family = "wasm"))]
#[cube]
fn q6_value(d: f32, s: u32, lo: u32, hi: u32, quad: u32) -> f32 {
    let low_bits = (lo >> ((quad / 2u32) * 4u32)) & 15u32;
    let high_bits = (hi >> (quad * 2u32)) & 3u32;
    let q = f32::cast_from(low_bits | (high_bits << 4u32)) - 32.0f32;
    let scale = f32::cast_from(s ^ 128u32) - 128.0f32;
    d * scale * q
}

#[cfg(not(target_family = "wasm"))]
#[cube]
impl PackedRead for Q6KWords {
    fn at(w: &Array<u32>, row: u32, e: u32, n_in: u32) -> f32 {
        let base = (row * (n_in / 256u32) + e / 256u32) * 210u32;
        let half = (e / 128u32) % 2u32;
        let quad = (e / 32u32) % 4u32;
        let lo = byte_at(w, base + half * 64u32 + e % 64u32);
        let hi = byte_at(w, base + 128u32 + half * 32u32 + e % 32u32);
        let s = byte_at(w, base + 192u32 + (e / 16u32) % 16u32);
        q6_value(half_at(w, base + 208u32), s, lo, hi, quad)
    }
}

#[cfg(not(target_family = "wasm"))]
#[cube]
impl DecodeLane for Q6KWords {
    fn dot(w: &Array<u32>, x: &Array<f32>, row: u32, n_in: u32) -> f32 {
        let u = UNIT_POS;
        let quad = u / 32u32;
        let blocks = n_in / 256u32;
        let mut acc = 0.0f32;
        for k in 0..blocks {
            let base = (row * blocks + k) * 210u32;
            // 210-byte blocks alternate between low and high halves of a word.
            let d = weight_f16(w, base / 2u32 + 104u32);
            for h in 0..2u32 {
                let lo = byte_at(w, base + h * 64u32 + u);
                let hi = byte_at(w, base + 128u32 + h * 32u32 + u % 32u32);
                let s = base + 192u32 + h * 8u32 + u / 16u32;
                let e = usize::cast_from(k * 256u32 + h * 128u32 + u);
                acc += q6_value(d, byte_at(w, s), lo, hi, quad) * x[e];
                acc += q6_value(d, byte_at(w, s + 4u32), lo, hi, quad + 2u32) * x[e + 64];
            }
        }
        acc
    }
}

/// `Q8_0` element `(row, e)`: `block_q8_0 { f16 d; i8 qs[32]; }` (34 B).
#[cube]
pub fn weight_q8_0(w: &Array<u32>, row: u32, e: u32, n_in: u32) -> f32 {
    let base = (row * (n_in / 32u32) + e / 32u32) * 34u32;
    let d = half_at(w, base);
    let q = byte_at(w, base + 2u32 + e % 32u32);
    let mut v = f32::cast_from(q);
    if q >= 128u32 {
        v -= 256.0f32;
    }
    v * d
}

/// `Q1_0` element `(row, e)`: `block_q1_0 { f16 d; u8 qs[16]; }` (18 B),
/// bit `j` LSB-first, set ⇒ `+d`, clear ⇒ `-d` (PrismML `dequantize_row_q1_0`).
#[cube]
pub fn weight_q1_0(w: &Array<u32>, row: u32, e: u32, n_in: u32) -> f32 {
    let base = (row * (n_in / 128u32) + e / 128u32) * 18u32;
    let d = half_at(w, base);
    let bits = byte_at(w, base + 2u32 + (e % 128u32) / 8u32);
    let mut v = 0.0f32 - d;
    if ((bits >> (e % 8u32)) & 1u32) == 1u32 {
        v = d;
    }
    v
}
