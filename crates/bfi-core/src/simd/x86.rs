//! AVX2 + FMA (+ F16C) kernels (x86_64). [`KERNELS`] is installed only after
//! [`available`] confirmed all three features at runtime; every entry point relies on it.
//!
//! Each kernel dequantizes in registers and accumulates `w·y` with FMA in 8-wide lanes
//! over several independent accumulator chains (so FMA latency does not serialize the
//! loop), then reduces once per row — no per-row buffers. Block scales convert with
//! F16C (f16 → f32 is exact, so this equals the scalar conversion). Results agree with
//! the scalar references to float rounding; `axpy` multiplies and adds separately, so
//! it stays bit-identical to scalar.

use core::arch::x86_64::*;

use bfi_gguf::{get_scale_min_k4, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

use super::{Kernels, SimdLevel, Q1_0_BLOCK_BYTES};

const Q8_0_BYTES: usize = 34;
const Q4_K_BYTES: usize = 144;
const Q6_K_BYTES: usize = 210;
const QK_K: usize = 256;

/// AVX2, FMA and F16C all present on this CPU.
pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

pub(super) static KERNELS: Kernels = Kernels {
    level: SimdLevel::Avx2Fma,
    dot_f32,
    axpy,
    rows: &[
        (TYPE_Q1_0, dot_q1_0_row),
        (TYPE_Q8_0, dot_q8_0_row),
        (TYPE_Q4_K, dot_q4_k_row),
        (TYPE_Q6_K, dot_q6_k_row),
    ],
};

// Safe entry points for the table. SAFETY (all six): the table is only installed, and
// the tests only call these, after `available()` returned true.
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: see above — AVX2 + FMA + F16C are present.
    unsafe { dot_f32_avx2(a, b) }
}
fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
    // SAFETY: see above — AVX2 + FMA + F16C are present.
    unsafe { axpy_avx2(out, w, x) }
}
fn dot_q1_0_row(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: see above — AVX2 + FMA + F16C are present.
    unsafe { q1_0_avx2(row, x) }
}
fn dot_q8_0_row(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: see above — AVX2 + FMA + F16C are present.
    unsafe { q8_0_avx2(row, x) }
}
fn dot_q4_k_row(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: see above — AVX2 + FMA + F16C are present.
    unsafe { q4_k_avx2(row, x) }
}
fn dot_q6_k_row(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: see above — AVX2 + FMA + F16C are present.
    unsafe { q6_k_avx2(row, x) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

/// `(a + b) + (c + d)` of four accumulator chains, reduced.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn hsum4(t: [__m256; 4]) -> f32 {
    hsum(_mm256_add_ps(
        _mm256_add_ps(t[0], t[1]),
        _mm256_add_ps(t[2], t[3]),
    ))
}

/// The little-endian f16 at `b[off..off + 2]`, widened exactly.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn f16_at(b: &[u8], off: usize) -> f32 {
    let bits = u16::from_le_bytes([b[off], b[off + 1]]);
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

/// 8 floats at `p`. SAFETY (caller): `p..p+8` is in bounds.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load8(p: *const f32) -> __m256 {
    // SAFETY: the caller guarantees 8 readable floats at `p`.
    unsafe { _mm256_loadu_ps(p) }
}

/// 16 bytes at `p`. SAFETY (caller): `p..p+16` is in bounds.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load16(p: *const u8) -> __m128i {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    unsafe { _mm_loadu_si128(p as *const __m128i) }
}

/// Bytes `[0, 8)` and `[8, 16)` of `v`, zero-extended, as two vectors of 8 floats.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn widen_u8(v: __m128i) -> (__m256, __m256) {
    let a = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
    let b = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(v)));
    (a, b)
}

/// Bytes `[0, 8)` and `[8, 16)` of `v`, sign-extended, as two vectors of 8 floats.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn widen_i8(v: __m128i) -> (__m256, __m256) {
    let a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
    let b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v)));
    (a, b)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for (k, acc) in acc.iter_mut().enumerate() {
            // SAFETY: i + 8k + 8 <= i + 32 <= n for both slices.
            let (va, vb) = unsafe { (load8(pa.add(i + 8 * k)), load8(pb.add(i + 8 * k))) };
            *acc = _mm256_fmadd_ps(va, vb, *acc);
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: i + 8 <= n for both slices.
        let (va, vb) = unsafe { (load8(pa.add(i)), load8(pb.add(i))) };
        acc[0] = _mm256_fmadd_ps(va, vb, acc[0]);
        i += 8;
    }
    let mut s = hsum4(acc);
    for j in i..n {
        s += a[j] * b[j];
    }
    s
}

#[target_feature(enable = "avx2,fma,f16c")]
fn axpy_avx2(out: &mut [f32], w: f32, x: &[f32]) {
    let n = out.len().min(x.len());
    let wv = _mm256_set1_ps(w);
    let (po, px) = (out.as_mut_ptr(), x.as_ptr());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n for both slices; `out` is uniquely borrowed.
        unsafe {
            let r = _mm256_add_ps(load8(po.add(i)), _mm256_mul_ps(wv, load8(px.add(i))));
            _mm256_storeu_ps(po.add(i), r);
        }
        i += 8;
    }
    for j in i..n {
        out[j] += w * x[j];
    }
}

/// The 8 sign masks of one `Q1_0` byte: the f32 sign bit where the bit is CLEAR.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn q1_flip(byte: u8, sel: __m256i, sign: __m256i) -> __m256 {
    let set = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(byte as i32), sel), sel);
    _mm256_castsi256_ps(_mm256_andnot_si256(set, sign))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn q1_0_avx2(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % Q1_0_BLOCK_BYTES, 0);
    let n_blocks = row.len() / Q1_0_BLOCK_BYTES;
    assert!(
        x.len() >= n_blocks * 128,
        "Q1_0 row of {n_blocks} blocks needs {} activations",
        n_blocks * 128
    );
    let sel = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let sign = _mm256_set1_epi32(i32::MIN);
    let mut total = [_mm256_setzero_ps(); 2];
    for b in 0..n_blocks {
        let blk = &row[b * Q1_0_BLOCK_BYTES..(b + 1) * Q1_0_BLOCK_BYTES];
        let d = _mm256_set1_ps(f16_at(blk, 0));
        let y = x[b * 128..b * 128 + 128].as_ptr();
        let mut a = [_mm256_setzero_ps(); 4];
        for j in (0..16).step_by(4) {
            for (k, a) in a.iter_mut().enumerate() {
                // SAFETY: (j + k) * 8 + 8 <= 128, the block's activation slice above.
                let yv = unsafe { load8(y.add((j + k) * 8)) };
                *a = _mm256_add_ps(*a, _mm256_xor_ps(yv, q1_flip(blk[2 + j + k], sel, sign)));
            }
        }
        let s = _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
        total[b & 1] = _mm256_fmadd_ps(s, d, total[b & 1]);
    }
    hsum(_mm256_add_ps(total[0], total[1]))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn q8_0_avx2(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % Q8_0_BYTES, 0);
    let n_blocks = row.len() / Q8_0_BYTES;
    assert!(
        x.len() >= n_blocks * 32,
        "Q8_0 row of {n_blocks} blocks needs {} activations",
        n_blocks * 32
    );
    let mut total = [_mm256_setzero_ps(); 2];
    for b in 0..n_blocks {
        let blk = &row[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
        let d = _mm256_set1_ps(f16_at(blk, 0));
        let y = x[b * 32..b * 32 + 32].as_ptr();
        // SAFETY: 2 × 16 `qs` bytes (the block's 32 after the scale) and 32 activations.
        let (lo, hi, y0, y1, y2, y3) = unsafe {
            let q = blk.as_ptr().add(2);
            (
                load16(q),
                load16(q.add(16)),
                load8(y),
                load8(y.add(8)),
                load8(y.add(16)),
                load8(y.add(24)),
            )
        };
        let (w0, w1) = widen_i8(lo);
        let (w2, w3) = widen_i8(hi);
        let a = _mm256_fmadd_ps(w1, y1, _mm256_mul_ps(w0, y0));
        let c = _mm256_fmadd_ps(w3, y3, _mm256_mul_ps(w2, y2));
        total[b & 1] = _mm256_fmadd_ps(_mm256_add_ps(a, c), d, total[b & 1]);
    }
    hsum(_mm256_add_ps(total[0], total[1]))
}

/// `acc += (a·q − c) · y` over 16 weights `q` (u8 lanes of `nib`) and `y[0..16]`.
/// SAFETY (caller): `y..y+16` is in bounds.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_k_16(nib: __m128i, a: __m256, c: __m256, y: *const f32, acc: __m256) -> __m256 {
    let (q0, q1) = widen_u8(nib);
    // SAFETY: the caller guarantees 16 readable floats at `y`.
    let (y0, y1) = unsafe { (load8(y), load8(y.add(8))) };
    let acc = _mm256_fmadd_ps(_mm256_fmsub_ps(a, q0, c), y0, acc);
    _mm256_fmadd_ps(_mm256_fmsub_ps(a, q1, c), y1, acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn q4_k_avx2(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % Q4_K_BYTES, 0);
    let n_blocks = row.len() / Q4_K_BYTES;
    assert!(
        x.len() >= n_blocks * QK_K,
        "Q4_K row of {n_blocks} blocks needs {} activations",
        n_blocks * QK_K
    );
    let mask = _mm_set1_epi8(0x0F);
    // Chains: (low nibbles, high nibbles) × (first, second 16 bytes of a group).
    let mut t = [_mm256_setzero_ps(); 4];
    for b in 0..n_blocks {
        let blk = &row[b * Q4_K_BYTES..(b + 1) * Q4_K_BYTES];
        let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
        let scales = &blk[4..16];
        let qs = blk[16..].as_ptr();
        let y = x[b * QK_K..(b + 1) * QK_K].as_ptr();
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * g, scales);
            let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
            let (a1, c1) = (
                _mm256_set1_ps(d * sc1 as f32),
                _mm256_set1_ps(dmin * m1 as f32),
            );
            let (a2, c2) = (
                _mm256_set1_ps(d * sc2 as f32),
                _mm256_set1_ps(dmin * m2 as f32),
            );
            for h in 0..2 {
                // SAFETY: 32g + 16h + 16 <= 128 qs bytes; activations 64g + 32 + 16h + 16 <= 256.
                unsafe {
                    let v = load16(qs.add(32 * g + 16 * h));
                    let lo = _mm_and_si128(v, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), mask);
                    t[2 * h] = q4_k_16(lo, a1, c1, y.add(64 * g + 16 * h), t[2 * h]);
                    t[2 * h + 1] = q4_k_16(hi, a2, c2, y.add(64 * g + 32 + 16 * h), t[2 * h + 1]);
                }
            }
        }
    }
    hsum4(t)
}

/// `acc += ds · Σ q·y` over 16 signed weights (i8 lanes of `q`) and `y[0..16]`.
/// SAFETY (caller): `y..y+16` is in bounds.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6_k_16(q: __m128i, ds: f32, y: *const f32, acc: __m256) -> __m256 {
    let (q0, q1) = widen_i8(q);
    // SAFETY: the caller guarantees 16 readable floats at `y`.
    let (y0, y1) = unsafe { (load8(y), load8(y.add(8))) };
    let s = _mm256_fmadd_ps(q1, y1, _mm256_mul_ps(q0, y0));
    _mm256_fmadd_ps(s, _mm256_set1_ps(ds), acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn q6_k_avx2(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % Q6_K_BYTES, 0);
    let n_blocks = row.len() / Q6_K_BYTES;
    assert!(
        x.len() >= n_blocks * QK_K,
        "Q6_K row of {n_blocks} blocks needs {} activations",
        n_blocks * QK_K
    );
    let low4 = _mm_set1_epi8(0x0F);
    let (bits01, bits23, bits45, bits67) = (
        _mm_set1_epi8(0x03),
        _mm_set1_epi8(0x0C),
        _mm_set1_epi8(0x30),
        _mm_set1_epi8(0xC0u8 as i8),
    );
    let bias = _mm_set1_epi8(32);
    // One chain per quarter of a half-block (k = 0..4).
    let mut t = [_mm256_setzero_ps(); 4];
    for b in 0..n_blocks {
        let blk = &row[b * Q6_K_BYTES..(b + 1) * Q6_K_BYTES];
        let d = f16_at(blk, 208);
        for n in 0..2 {
            let ql = blk[n * 64..].as_ptr();
            let qh = blk[128 + n * 32..].as_ptr();
            let sc = &blk[192 + n * 8..192 + n * 8 + 8];
            let y = x[b * QK_K + n * 128..b * QK_K + n * 128 + 128].as_ptr();
            for h in 0..2 {
                // SAFETY: ql reads [16h, 16h+16) and [32+16h, 48+16h) of the half's 64
                // bytes; qh reads [16h, 16h+16) of its 32; activations 96 + 16h + 16 <= 128.
                unsafe {
                    let (l0, l1, hb) = (
                        load16(ql.add(16 * h)),
                        load16(ql.add(32 + 16 * h)),
                        load16(qh.add(16 * h)),
                    );
                    let q = [
                        _mm_or_si128(
                            _mm_and_si128(l0, low4),
                            _mm_slli_epi16::<4>(_mm_and_si128(hb, bits01)),
                        ),
                        _mm_or_si128(
                            _mm_and_si128(l1, low4),
                            _mm_slli_epi16::<2>(_mm_and_si128(hb, bits23)),
                        ),
                        _mm_or_si128(
                            _mm_and_si128(_mm_srli_epi16::<4>(l0), low4),
                            _mm_and_si128(hb, bits45),
                        ),
                        _mm_or_si128(
                            _mm_and_si128(_mm_srli_epi16::<4>(l1), low4),
                            _mm_srli_epi16::<2>(_mm_and_si128(hb, bits67)),
                        ),
                    ];
                    for (k, q) in q.into_iter().enumerate() {
                        let ds = d * (sc[h + 2 * k] as i8 as f32);
                        t[k] = q6_k_16(_mm_sub_epi8(q, bias), ds, y.add(32 * k + 16 * h), t[k]);
                    }
                }
            }
        }
    }
    hsum4(t)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{assert_row_kernels_match_reference, skip_note};
    use super::*;

    #[test]
    fn avx2_kernels_match_their_scalar_references() {
        if !available() {
            skip_note("AVX2+FMA+F16C not detected; x86 kernel tests skipped");
            return;
        }
        assert_row_kernels_match_reference(&KERNELS);
    }

    #[test]
    fn f16c_scale_conversion_is_exact() {
        if !available() {
            skip_note("AVX2+FMA+F16C not detected; F16C test skipped");
            return;
        }
        for bits in [0u16, 0x3C00, 0xBC00, 0x0001, 0x7BFF, 0x2E66, 0x8000, 0x7C00] {
            let b = bits.to_le_bytes();
            // SAFETY: `available()` confirmed F16C.
            let got = unsafe { f16_at(&b, 0) };
            assert_eq!(
                got.to_bits(),
                bfi_gguf::f16_to_f32(bits).to_bits(),
                "{bits:#06x}"
            );
        }
    }
}
