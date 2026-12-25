//! One-token kernels over interleaved 16-row groups (`crate::simd::layout`) on AVX-512
//! VNNI: a zmm holds one i32 lane per row, so nothing is reduced across lanes.
//!
//! `vpdpbusd` wants the unsigned operand first, which the 4- and 6-bit codes are. A `Q8_0`
//! code is read as `w ⊕ 0x80 = w + 128` and `128 · Σ y` taken off once per block. The codes
//! of a step with two rows per byte are 32 bytes, so one zmm takes two steps, each half
//! against its own four activations, and the halves are added per sub-block.
//!
//! Every lane is its row's exact integer and the folds are `tile::k_fold`'s (`Q8_0`: the
//! tile's one FMA per block) in the same order: the 1-row tile's bits.

use core::arch::x86_64::*;

use super::k_row::with_high;
use super::load32;
use super::q8::hsum_i32;
use super::vnni::avx512_vnni;
use crate::simd::act::{BlockQ8K, BlockQ8_0};
use crate::simd::layout::{
    self as fmt, LayoutDot, LayoutKernel, LAYOUT_ROWS, Q4_K_CODES, Q4_K_MINS, Q4_K_SCALES, Q6_K_CODES, Q6_K_SCALES, Q6_K_STEP2, Q8_0_CODES,
};

/// The interleaved layouts this CPU has kernels for (`simd::layout`).
pub(crate) fn layouts() -> &'static [LayoutKernel] {
    // SAFETY (all three): the table is returned only after `avx512_vnni()` detected every
    // feature the kernels enable.
    static LAYOUTS: [LayoutKernel; 3] = [
        LayoutKernel { layout: &fmt::Q4_K, dot: LayoutDot::Q8K(|g, x, out| unsafe { q4_k(g, x, out) }) },
        LayoutKernel { layout: &fmt::Q6_K, dot: LayoutDot::Q8K(|g, x, out| unsafe { q6_k(g, x, out) }) },
        LayoutKernel { layout: &fmt::Q8_0, dot: LayoutDot::Q8_0(|g, x, out| unsafe { q8_0(g, x, out) }) },
    ];
    if avx512_vnni() { &LAYOUTS } else { &[] }
}

/// Bench only: hint the block `BFI_EXP_LEAD` bytes on.
#[inline(always)]
fn exp_ahead(g: *const u8, len: usize) {
    static LEAD: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("BFI_EXP_LEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    let lead = *LEAD;
    if lead > 0 {
        for l in (0..len).step_by(64) {
            crate::simd::ahead::prefetch_line(g.wrapping_add(lead + l));
        }
    }
}

/// `vpermd` indices of two steps: words `2k` in the low and `2k + 1` in the high half.
static TWO_STEPS: [[i32; 16]; 4] = {
    let mut t = [[0; 16]; 4];
    let mut i = 0;
    while i < 64 {
        t[i / 16][i % 16] = (i / 8) as i32;
        i += 1;
    }
    t
};

/// The activations of double step `k` (under 4) out of `y`'s words.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn two_steps(k: usize, y: __m512i) -> __m512i {
    // SAFETY: each index vector is 64 bytes.
    _mm512_permutexvar_epi32(unsafe { _mm512_loadu_si512(TWO_STEPS[k].as_ptr().cast()) }, y)
}

/// `[rows 0..8 | rows 8..16]` from the sums of two steps each.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn add_halves(low: __m512i, high: __m512i) -> __m512i {
    _mm512_add_epi32(_mm512_shuffle_i64x2::<0b01_00_01_00>(low, high), _mm512_shuffle_i64x2::<0b11_10_11_10>(low, high))
}

/// The four 6-bit vectors `layout` packs in 48 bytes. SAFETY (caller): 48 bytes at `p`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn six(p: *const u8) -> [__m128i; 4] {
    // SAFETY: the caller guarantees the 48 bytes.
    let [a, b, c] = [0, 16, 32].map(|at| unsafe { _mm_loadu_si128(p.add(at).cast()) });
    let m6 = _mm_set1_epi8(63);
    let bits = |v, keep| _mm_and_si128(v, _mm_set1_epi8(keep));
    let top = _mm_or_si128(
        _mm_or_si128(bits(_mm_srli_epi16::<6>(a), 0x03), bits(_mm_srli_epi16::<4>(b), 0x0C)),
        bits(_mm_srli_epi16::<2>(c), 0x30),
    );
    [_mm_and_si128(a, m6), _mm_and_si128(b, m6), _mm_and_si128(c, m6), top]
}

/// [`six`]'s vectors one after the other. SAFETY (caller): 48 bytes at `p`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn six_joined(p: *const u8) -> __m512i {
    // SAFETY: the caller guarantees the 48 bytes.
    let [a, b, c, d] = unsafe { six(p) };
    let low = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b);
    let high = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(c), d);
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high)
}

/// 16 rows' f16 at `p`, widened exactly. SAFETY (caller): 32 bytes at `p`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn scales16(p: *const u8) -> __m512 {
    // SAFETY: the caller guarantees the 32 bytes.
    _mm512_cvtph_ps(unsafe { load32(p) })
}

/// 16 rows' f64 accumulators.
type Acc = [__m512d; 2];

/// `tile::k_fold`'s one step per row: `acc = fma(d · dy, s, acc)` in f64.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn fold16(acc: &mut Acc, d: __m512, dy: __m512d, s: __m512i) {
    let d_high = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(d)));
    let (d0, d1) = (_mm512_cvtps_pd(_mm512_castps512_ps256(d)), _mm512_cvtps_pd(d_high));
    let (s0, s1) = (_mm512_cvtepi32_pd(_mm512_castsi512_si256(s)), _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(s)));
    acc[0] = _mm512_fmadd_pd(_mm512_mul_pd(d0, dy), s0, acc[0]);
    acc[1] = _mm512_fmadd_pd(_mm512_mul_pd(d1, dy), s1, acc[1]);
}

/// The accumulators rounded once to f32 (`tile::k_round`).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn round16(acc: &Acc, out: &mut [f32; LAYOUT_ROWS]) {
    for (a, o) in acc.iter().zip(out.chunks_exact_mut(8)) {
        // SAFETY: `o` is 8 floats.
        unsafe { _mm256_storeu_ps(o.as_mut_ptr(), _mm512_cvtpd_ps(*a)) };
    }
}

/// SAFETY (caller): `avx512_vnni()` held.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn q4_k(g: &[u8], x: &[BlockQ8K], out: &mut [f32; LAYOUT_ROWS]) {
    fmt::Q4_K.check(g, x);
    let (zero, m4) = (_mm512_setzero_si512(), _mm512_set1_epi8(15));
    let mut acc = [_mm512_setzero_pd(); 2];
    for (g, x) in g.chunks_exact(fmt::Q4_K.group_bytes()).zip(x) {
        let g = g.as_ptr();
        exp_ahead(g, 2304);
        // SAFETY (whole block): `check` gives a whole 2304-byte block per activation block,
        // and every offset below is inside it.
        unsafe {
            let sc = [six(g.add(Q4_K_SCALES)), six(g.add(Q4_K_SCALES + 48))];
            let mut s = zero;
            for j in 0..8 {
                let q = g.add(Q4_K_CODES + 256 * j);
                let y = _mm512_castsi256_si512(load32(x.qs.as_ptr().add(32 * j).cast()));
                let (mut low, mut all) = (zero, zero);
                for k in 0..4 {
                    let (v, y) = (_mm512_loadu_si512(q.add(64 * k).cast()), two_steps(k, y));
                    low = _mm512_dpbusd_epi32(low, _mm512_and_si512(v, m4), y);
                    all = _mm512_dpbusd_epi32(all, v, y);
                }
                let t = add_halves(low, _mm512_sub_epi32(all, low));
                s = _mm512_add_epi32(s, _mm512_mullo_epi32(t, _mm512_cvtepu8_epi32(sc[j / 4][j % 4])));
            }
            // 16 times the high rows' sums: at most 256 · 15 · 63 · 127 · 16 < 2^29.
            let s = _mm512_srav_epi32(s, _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4));
            // Σ y of each sub-block as `128 · hi + lo`, `lo` in 0..128, both an i8.
            let y = _mm256_madd_epi16(_mm256_loadu_si256(x.bsums.as_ptr().cast()), _mm256_set1_epi16(1));
            let lo = _mm256_cvtepi32_epi8(_mm256_and_si256(y, _mm256_set1_epi32(127)));
            let hi = _mm256_cvtepi32_epi8(_mm256_srai_epi32::<7>(y));
            let (mn0, mn1) = (six_joined(g.add(Q4_K_MINS)), six_joined(g.add(Q4_K_MINS + 48)));
            let mins = |y: __m128i| {
                let first = _mm512_dpbusd_epi32(zero, mn0, _mm512_broadcastd_epi32(y));
                _mm512_dpbusd_epi32(first, mn1, _mm512_broadcastd_epi32(_mm_srli_si128::<4>(y)))
            };
            let m = _mm512_add_epi32(mins(lo), _mm512_slli_epi32::<7>(mins(hi)));
            let dy = _mm512_set1_pd(f64::from(x.d));
            fold16(&mut acc, scales16(g), dy, s);
            let sign = _mm512_set1_epi32(i32::MIN);
            let dmin = _mm512_castps_si512(scales16(g.add(2 * LAYOUT_ROWS)));
            fold16(&mut acc, _mm512_castsi512_ps(_mm512_xor_si512(dmin, sign)), dy, m);
        }
    }
    round16(&acc, out);
}

/// SAFETY (caller): `avx512_vnni()` held.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn q6_k(g: &[u8], x: &[BlockQ8K], out: &mut [f32; LAYOUT_ROWS]) {
    fmt::Q6_K.check(g, x);
    // The two bits above rows 0..8's nibbles, and above rows 8..16's, rotated to bit 4 in
    // the first and in the second step.
    let (to_low, to_high) = (_mm512_setr_epi64(E4, E4, E4, E4, 0, 0, 0, 0), _mm512_setr_epi64(E2, E2, E2, E2, E30, E30, E30, E30));
    const E4: i64 = 4 << 32 | 4;
    const E2: i64 = 2 << 32 | 2;
    const E30: i64 = 30 << 32 | 30;
    let mut acc = [_mm512_setzero_pd(); 2];
    for (g, x) in g.chunks_exact(fmt::Q6_K.group_bytes()).zip(x) {
        let g = g.as_ptr();
        exp_ahead(g, 3360);
        // SAFETY (whole block): `check` gives a whole 3360-byte block per activation block,
        // and every offset below is inside it.
        unsafe {
            let mut s = _mm512_setzero_si512();
            for j in 0..16 {
                let y = _mm512_castsi128_si512(_mm_loadu_si128(x.qs.as_ptr().add(16 * j).cast()));
                let (mut low, mut high) = (_mm512_setzero_si512(), _mm512_setzero_si512());
                for c in 0..2 {
                    let q = g.add(Q6_K_CODES + Q6_K_STEP2 * (2 * j + c));
                    let (v, y) = (_mm512_loadu_si512(q.cast()), two_steps(c, y));
                    let top = _mm512_broadcast_i64x4(load32(q.add(64)));
                    low = _mm512_dpbusd_epi32(low, with_high(v, _mm512_rolv_epi32(top, to_low), 63), y);
                    high = _mm512_dpbusd_epi32(high, with_high(_mm512_srli_epi16::<4>(v), _mm512_rolv_epi32(top, to_high), 63), y);
                }
                // The code is `u − 32`: the exact `Σ (u − 32)·y`.
                let t = _mm512_add_epi32(add_halves(low, high), _mm512_set1_epi32(-32 * i32::from(x.bsums[j])));
                let a = _mm512_cvtepi8_epi32(_mm_loadu_si128(g.add(Q6_K_SCALES + 16 * j).cast()));
                s = _mm512_add_epi32(s, _mm512_mullo_epi32(t, a));
            }
            fold16(&mut acc, scales16(g), _mm512_set1_pd(f64::from(x.d)), s);
        }
    }
    round16(&acc, out);
}

/// SAFETY (caller): `avx512_vnni()` held.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn q8_0(g: &[u8], x: &[BlockQ8_0], out: &mut [f32; LAYOUT_ROWS]) {
    fmt::Q8_0.check(g, x);
    let flip = _mm512_set1_epi8(i8::MIN);
    let mut acc = _mm512_setzero_ps();
    for (g, x) in g.chunks_exact(fmt::Q8_0.group_bytes()).zip(x) {
        let (g, y) = (g.as_ptr(), x.qs.as_ptr());
        exp_ahead(g, 544);
        // SAFETY (whole block): `check` gives a whole 544-byte block per activation block,
        // and every offset below is inside it; `y` is 32 bytes.
        unsafe {
            let sum = hsum_i32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(1), load32(y.cast())));
            let mut s = _mm512_set1_epi32(-128 * sum);
            for k in 0..8 {
                let w = _mm512_loadu_si512(g.add(Q8_0_CODES + 64 * k).cast());
                let y = _mm512_set1_epi32(y.add(4 * k).cast::<i32>().read_unaligned());
                s = _mm512_dpbusd_epi32(s, _mm512_xor_si512(w, flip), y);
            }
            acc = _mm512_fmadd_ps(_mm512_mul_ps(scales16(g), _mm512_set1_ps(x.d)), _mm512_cvtepi32_ps(s), acc);
        }
    }
    // SAFETY: `out` is 16 floats.
    unsafe { _mm512_storeu_ps(out.as_mut_ptr(), acc) };
}
