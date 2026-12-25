//! AVX-512 softmax, SwiGLU and activation quantizer: the scalar loops of
//! `cpu::elementwise` and `simd::act` 16 elements at a time, the same float operations per
//! element in the same order (the softmax's sum stays one running sum in key order).
//!
//! `exp` is the published table-driven `expf` of Arm's optimized-routines, which glibc's
//! `expf` (what `f32::exp` calls on Linux) also is: `x·32/ln 2 = k + r`, a 32-entry table
//! of `2^(k/32)` and a cubic in `r`, all in f64, rounded once to f32. Its f64 result is
//! within 1e-10 relative, so the f32 is the same as any libm's but for near-ties; against
//! glibc, whose operations these are, it is the same outright. The constants are from
//! optimized-routines (MIT); see `THIRD_PARTY_NOTICES` at the repository root.

use core::arch::x86_64::*;

/// `bits(2^(i/32)) − (i << 47)`: adding `k << 47` gives `2^(k/32)` for `i = k mod 32`.
static EXP2_32: [u64; 32] = [
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
];
/// `32 / ln 2`, and the cubic's coefficients for `r` in 1/32 units.
const INV_LN2_32: f64 = f64::from_bits(0x4047_1547_652b_82fe);
const C0: f64 = f64::from_bits(0x3ebc_6af8_4b91_2394);
const C1: f64 = f64::from_bits(0x3f2e_bfce_50fa_c4f3);
const C2: f64 = f64::from_bits(0x3f96_2e42_ff0c_52d6);
/// `1.5 · 2^52`: adding it rounds to an integer held in the low mantissa bits.
const SHIFT: f64 = 6_755_399_441_055_744.0;
/// Below `ln(2^-150)`, where every `exp` rounds to 0; keeps `k` in the table's range.
const EXP_LO: f32 = -110.0;

/// `exp` of 8 f64 values in `[EXP_LO, 0]` (a NaN stays NaN), before the rounding to f32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn exp8(x: __m512d) -> __m512d {
    let (inv, shift) = (_mm512_set1_pd(INV_LN2_32), _mm512_set1_pd(SHIFT));
    let kd = _mm512_fmadd_pd(inv, x, shift);
    let k = _mm512_castpd_si512(kd);
    let r = _mm512_fmsub_pd(inv, x, _mm512_sub_pd(kd, shift));
    let t = EXP2_32.as_ptr().cast::<f64>();
    // SAFETY: four times 8 f64 of the 32-entry table.
    let (t0, t1, t2, t3) = unsafe { (_mm512_loadu_pd(t), _mm512_loadu_pd(t.add(8)), _mm512_loadu_pd(t.add(16)), _mm512_loadu_pd(t.add(24))) };
    let upper = _mm512_test_epi64_mask(k, _mm512_set1_epi64(16));
    let t = _mm512_mask_blend_pd(upper, _mm512_permutex2var_pd(t0, k, t1), _mm512_permutex2var_pd(t2, k, t3));
    let s = _mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(t), _mm512_slli_epi64::<47>(k)));
    let z = _mm512_fmadd_pd(_mm512_set1_pd(C0), r, _mm512_set1_pd(C1));
    let y = _mm512_fmadd_pd(_mm512_set1_pd(C2), r, _mm512_set1_pd(1.0));
    let y = _mm512_fmadd_pd(z, _mm512_mul_pd(r, r), y);
    _mm512_mul_pd(y, s)
}

/// `exp(x)` for `x ≤ 0` (`-inf` gives 0, a NaN stays NaN).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn exp_nonpositive(x: __m512) -> __m512 {
    // `max(lo, x)` returns its second operand when either is NaN.
    let x = _mm512_max_ps(_mm512_set1_ps(EXP_LO), x);
    let high = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(x)));
    let lo = _mm512_cvtpd_ps(exp8(_mm512_cvtps_pd(_mm512_castps512_ps256(x))));
    let hi = _mm512_cvtpd_ps(exp8(_mm512_cvtps_pd(high)));
    _mm512_castpd_ps(_mm512_insertf64x4::<1>(_mm512_castps_pd(_mm512_castps256_ps512(lo)), _mm256_castps_pd(hi)))
}

/// The lanes of the `n ≤ 16` elements left.
#[inline(always)]
fn lanes(n: usize) -> __mmask16 {
    if n >= 16 { !0 } else { (1 << n) - 1 }
}

/// `cpu::elementwise::softmax_row_scalar`.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn softmax(row: &mut [f32]) {
    let least = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut max = least;
    for c in row.chunks(16) {
        // SAFETY (every masked load / store here): only the chunk's own lanes are touched.
        let v = unsafe { _mm512_mask_loadu_ps(least, lanes(c.len()), c.as_ptr()) };
        // A NaN in `v` keeps `max` (the second operand), as `v > max` does.
        max = _mm512_max_ps(v, max);
    }
    let mut m = [0.0f32; 16];
    // SAFETY: 16 floats.
    unsafe { _mm512_storeu_ps(m.as_mut_ptr(), max) };
    let max = _mm512_set1_ps(m.iter().fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a }));
    let inf = _mm512_set1_ps(f32::INFINITY);
    let mut sum = 0.0f32;
    for c in row.chunks_mut(16) {
        let on = lanes(c.len());
        // SAFETY: as above.
        unsafe {
            let v = _mm512_maskz_loadu_ps(on, c.as_ptr());
            // Non-finite scores weigh 0; adding that 0 leaves the running sum's bits.
            let finite = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(_mm512_abs_ps(v), inf);
            let e = _mm512_maskz_mov_ps(finite, exp_nonpositive(_mm512_sub_ps(v, max)));
            _mm512_mask_storeu_ps(c.as_mut_ptr(), on, e);
        }
        for &e in c.iter() {
            sum += e;
        }
    }
    if sum > 0.0 {
        for s in row.iter_mut() {
            *s /= sum;
        }
    }
}

/// `gate[i] = silu_f(gate[i]) · up[i]`: `exp(−|x|)` serves both branches of `sigmoid_f`.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn swiglu(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "swiglu: gate vs up");
    let (one, sign) = (_mm512_set1_ps(1.0), _mm512_castps_si512(_mm512_set1_ps(-0.0)));
    for (g, u) in gate.chunks_mut(16).zip(up.chunks(16)) {
        let on = lanes(g.len());
        // SAFETY: only the chunks' own lanes are touched (equal lengths, checked above).
        unsafe {
            let x = _mm512_maskz_loadu_ps(on, g.as_ptr());
            let z = exp_nonpositive(_mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(x), sign)));
            // `1 / (1 + z)` for x ≥ 0, else (and for a NaN) `z / (1 + z)`.
            let up_side = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, _mm512_setzero_ps());
            let sig = _mm512_div_ps(_mm512_mask_blend_ps(up_side, z, one), _mm512_add_ps(one, z));
            let y = _mm512_mul_ps(_mm512_mul_ps(x, sig), _mm512_maskz_loadu_ps(on, u.as_ptr()));
            _mm512_mask_storeu_ps(g.as_mut_ptr(), on, y);
        }
    }
}

/// `act::quantize_into`: the same scale and, per element, `nearest_int`'s own bit
/// operations and clamp.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn quantize(x: &[f32], qs: &mut [i8]) -> f32 {
    assert_eq!(x.len(), qs.len(), "quantize: floats vs codes");
    let inf = _mm512_set1_ps(f32::INFINITY);
    let mut amax = _mm512_setzero_ps();
    let mut finite: __mmask16 = !0;
    for c in x.chunks(16) {
        // SAFETY: only the chunk's own lanes are read.
        let a = _mm512_abs_ps(unsafe { _mm512_maskz_loadu_ps(lanes(c.len()), c.as_ptr()) });
        finite &= _mm512_cmp_ps_mask::<_CMP_LT_OQ>(a, inf);
        amax = _mm512_max_ps(a, amax);
    }
    if finite != !0 {
        qs.fill(0);
        return f32::NAN;
    }
    let amax = _mm512_reduce_max_ps(amax);
    if amax == 0.0 {
        qs.fill(0);
        return 0.0;
    }
    let iscale = 127.0 / amax;
    let (scale, round) = (_mm512_set1_ps(iscale), _mm512_set1_ps(12_582_912.0));
    let (mantissa, bias) = (_mm512_set1_epi32(0x007F_FFFF), _mm512_set1_epi32(0x0040_0000));
    let (lo, hi) = (_mm512_set1_epi32(-127), _mm512_set1_epi32(127));
    for (q, c) in qs.chunks_mut(16).zip(x.chunks(16)) {
        let on = lanes(c.len());
        // SAFETY: only the chunks' own lanes are touched (equal lengths, checked above).
        unsafe {
            let v = _mm512_add_ps(_mm512_mul_ps(scale, _mm512_maskz_loadu_ps(on, c.as_ptr())), round);
            let i = _mm512_sub_epi32(_mm512_and_si512(_mm512_castps_si512(v), mantissa), bias);
            let i = _mm512_max_epi32(lo, _mm512_min_epi32(hi, i));
            _mm512_mask_cvtepi32_storeu_epi8(q.as_mut_ptr(), on, i);
        }
    }
    1.0 / iscale
}
