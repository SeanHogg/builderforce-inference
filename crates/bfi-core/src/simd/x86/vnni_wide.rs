//! AVX-512 VNNI 16-row group kernels ([`crate::simd::wide`]): 16 repacked weight rows ×
//! `T` tokens on zmm `vpdpbusd`, one row per lane, the activation dword broadcast from the
//! token panel as the instruction's memory operand. The rows are interleaved as in
//! ik_llama.cpp's `_r8` groups (see `THIRD_PARTY_NOTICES`), at twice the width. Against the 8-row kernels in
//! [`super::vnni_group`] that is twice the rows per multiply, no activation permute and
//! one weight load per 8 tokens instead of 4.
//!
//! Each lane is the 1-row tile's exact integer, and the epilogue its float operations in
//! its order, so the outputs are the tile's bit for bit:
//! - **q8** ([`q8_wide`]: `Q8_0`, `Q1_0`, `PQ2_0`, `PTQ1_0`). `vpdpbusd` multiplies u8 by
//!   s8 and only the s8 operand can be a broadcast, so the weights are the unsigned side:
//!   the repack stores `w + 128 ∈ [0, 255]`, and every sum starts from the panel's
//!   `−128·Σy`: `−128·Σy + Σ(w + 128)·y = Σ w·y`, exact in i32 (`|·| ≤ 32·255·128`).
//!   Then `acc = fma(d_w·d_y, Σ, acc)` per block (`group::q8_fold`).
//! - **k** ([`k_wide`]: `Q4_K`, `Q5_K`, `Q6_K`). `u ∈ [0, 63]` is unsigned already, so
//!   `X = Σ u·y` needs no offset. `S = Σ_j a_j·X_j` is formed one of three ways, all exact:
//!   [`BY_16_MADD`] (`Q4_K`): `|X| ≤ 16·15·128 = 30720` over 16 weights fits i16, so
//!   `vpdpwssd` by the i16 pair `(a, 0)` adds `a·X` (the pair's high half is `X`'s sign,
//!   times 0) without the two-uop `vpmulld`; [`BY_32`] (`Q5_K`): one `vpmulld` per 32
//!   weights, which share a scale; [`BY_16`] (`Q6_K`): one per 16. `M = Σ b·bsum`, then
//!   the f64 fold of `tile::k_fold` (`k_fold_merged` with `MERGE`), rounded once.

use core::arch::x86_64::*;

use super::super::act::{BlockQ8K, BlockQ8_0};
use super::expand512;
use super::repack512::{self, K_BYTES, Q8_BYTES};
use crate::simd::repack::{k_a, k_b, k_q, put_steps, repack_codes_as, GROUP_ELEMS};
use crate::simd::wide::{wide_blocks, Expand, PanelBlock, PanelShape, TaskState, WideGroup, K_HEAD, Q8_HEAD, WIDE_ROWS};
use bfi_gguf::{
    pq2_0_codes, ptq1_0_codes, BLOCK_PQ2_0_BYTES, BLOCK_PTQ1_0_BYTES, QK_PQ2_0, QK_PTQ1_0, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0,
    TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0,
};

/// Fewest tokens for which packing a stored group beats its one-token kernel per token, on
/// 3072x1024 and 9728x2560: Xeon 8573C and 6975P-C (run 51780109656), EPYC 9V45 (run 51836324118).
/// `Q4_K` is packed later than the Xeons need (6): on the EPYC packing is slower at 5 tokens and
/// overlaps at 6 and 8. `Q6_K` gains from 2 on the Xeons, but not on the EPYC.
pub(super) const Q8_EXPAND_MIN_TOKENS: usize = 4;
pub(super) const Q4_K_EXPAND_MIN_TOKENS: usize = 8;
pub(super) const Q6_K_EXPAND_MIN_TOKENS: usize = 3;

/// How [`k_wide`] forms `S` (see the module doc).
const BY_16_MADD: u8 = 0;
const BY_32: u8 = 1;
const BY_16: u8 = 2;

/// The wide kernels, by type. SAFETY of the table and its closures: `super::prefill` returns it only after
/// `vnni::avx512_vnni()` held.
pub(super) static WIDE: [WideGroup; 7] = [
    WideGroup { type_id: TYPE_Q8_0, repack: |r, o| unsafe { repack512::q8_0(r, o) }, dot: wide_q8, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: Q8_BYTES, expand: Some(Expand { expand: |g, o| unsafe { expand512::q8_0::<128>(g, o) }, min_tokens: Q8_EXPAND_MIN_TOKENS }) },
    WideGroup { type_id: TYPE_Q1_0, repack: |r, o| unsafe { repack512::q1_0(r, o) }, dot: wide_q8, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: Q8_BYTES, expand: None },
    WideGroup { type_id: TYPE_PQ2_0, repack: |r, o| repack_u8(r, BLOCK_PQ2_0_BYTES, QK_PQ2_0, pq2_0_codes, o), dot: wide_q8, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: Q8_BYTES, expand: None },
    WideGroup { type_id: TYPE_PTQ1_0, repack: |r, o| repack_u8(r, BLOCK_PTQ1_0_BYTES, QK_PTQ1_0, ptq1_0_codes, o), dot: wide_q8, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: Q8_BYTES, expand: None },
    WideGroup { type_id: TYPE_Q4_K, repack: |r, o| unsafe { repack512::q4_k(r, o) }, dot: wide_q4_k, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: K_BYTES, expand: Some(Expand { expand: |g, o| unsafe { expand512::q4_k(g, o) }, min_tokens: Q4_K_EXPAND_MIN_TOKENS }) },
    WideGroup { type_id: TYPE_Q5_K, repack: |r, o| unsafe { repack512::q5_k(r, o) }, dot: wide_q5_k, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: K_BYTES, expand: None },
    WideGroup { type_id: TYPE_Q6_K, repack: |r, o| unsafe { repack512::q6_k(r, o) }, dot: wide_q6_k, panel: PanelShape::UNITS, hold: TaskState::none, group_bytes: K_BYTES, expand: Some(Expand { expand: |g, o| unsafe { expand512::q6_k(g, o) }, min_tokens: Q6_K_EXPAND_MIN_TOKENS }) },
];

/// The q8 step layout with each code `w` stored as the unsigned `w + 128`.
pub(super) fn repack_u8(rows: &[&[u8]], block_bytes: usize, block_elems: usize, codes: bfi_gguf::CodesFn, out: &mut [u8]) {
    fn put(dst: &mut [u8], r: usize, v: &[u8]) {
        let v: [u8; GROUP_ELEMS] = core::array::from_fn(|i| v[i] ^ 0x80);
        put_steps::<WIDE_ROWS>(dst, r, &v);
    }
    repack_codes_as::<WIDE_ROWS>(rows, block_bytes, block_elems, codes, put, out)
}

/// A [`crate::simd::wide::WideFn`] over a const-width kernel.
macro_rules! wide_dispatch {
    ($name:ident, $kernel:ident $(, $g:tt)*) => {
        fn $name(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
            // SAFETY: only `WIDE` holds these entries, used only where AVX-512 VNNI was
            // detected; the kernel checks its slices.
            unsafe {
                match out.len() {
                    1 => $kernel::<$($g,)* 1>(packed, panel, out),
                    2 => $kernel::<$($g,)* 2>(packed, panel, out),
                    3 => $kernel::<$($g,)* 3>(packed, panel, out),
                    4 => $kernel::<$($g,)* 4>(packed, panel, out),
                    5 => $kernel::<$($g,)* 5>(packed, panel, out),
                    6 => $kernel::<$($g,)* 6>(packed, panel, out),
                    7 => $kernel::<$($g,)* 7>(packed, panel, out),
                    8 => $kernel::<$($g,)* 8>(packed, panel, out),
                    n => panic!("wide group of {n} tokens"),
                }
            }
        }
    };
}
wide_dispatch!(wide_q8, q8_wide);
wide_dispatch!(wide_q4_k, k_wide, BY_16_MADD, false);
wide_dispatch!(wide_q5_k, k_wide, BY_32, false);
wide_dispatch!(wide_q6_k, k_wide, BY_16, true);

/// The panel word at `p` in every lane. SAFETY (caller): `p` is readable.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn bcast(p: *const u32) -> __m512i {
    // SAFETY: the caller's.
    _mm512_set1_epi32(unsafe { *p } as i32)
}

/// 64 bytes at `p`. SAFETY (caller): readable.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn load64(p: *const u8) -> __m512i {
    // SAFETY: the caller's.
    unsafe { _mm512_loadu_si512(p.cast()) }
}

/// The q8 kernel (see the module doc).
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn q8_wide<const T: usize>(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
    let words = <BlockQ8_0 as PanelBlock>::WORDS;
    let nb = wide_blocks::<BlockQ8_0>(packed, Q8_BYTES, panel, T);
    let mut acc = [_mm512_setzero_ps(); T];
    for b in 0..nb {
        // SAFETY (whole block): `wide_blocks` checked both slices: group block b is
        // Q8_BYTES at p, panel block b is WORDS · T words at y.
        unsafe {
            let p = packed.as_ptr().add(b * Q8_BYTES);
            let y = panel.as_ptr().add(b * words * T);
            let mut sum = [_mm512_setzero_si512(); T];
            for (t, s) in sum.iter_mut().enumerate() {
                *s = bcast(y.add(T + t));
            }
            for k in 0..GROUP_ELEMS / 4 {
                let w = load64(p.add(64 + 64 * k));
                for (t, s) in sum.iter_mut().enumerate() {
                    *s = _mm512_dpbusd_epi32(*s, w, bcast(y.add((Q8_HEAD + k) * T + t)));
                }
            }
            let d = _mm512_loadu_ps(p.cast());
            for t in 0..T {
                fold_q8(&mut acc[t], d, *y.add(t), sum[t]);
            }
        }
    }
    store_q8(out, &acc);
}

/// `acc = fma(d · dy, sum, acc)` per row; `dy` is the activation scale's bits.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn fold_q8(acc: &mut __m512, d: __m512, dy: u32, sum: __m512i) {
    let scale = _mm512_mul_ps(d, _mm512_castsi512_ps(_mm512_set1_epi32(dy as i32)));
    *acc = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(sum), *acc);
}

/// A q8 tile's rows, one vector per token.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn store_q8(out: &mut [[f32; WIDE_ROWS]], acc: &[__m512]) {
    for (o, a) in out.iter_mut().zip(acc) {
        // SAFETY: `o` is 16 floats.
        unsafe { _mm512_storeu_ps(o.as_mut_ptr(), *a) };
    }
}

/// 16 f32 lanes as two f64 vectors, exactly.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn wide_ps(v: __m512) -> [__m512d; 2] {
    let high = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)));
    [_mm512_cvtps_pd(_mm512_castps512_ps256(v)), _mm512_cvtps_pd(high)]
}

/// 16 i32 lanes as two f64 vectors, exactly.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn wide_epi32(v: __m512i) -> [__m512d; 2] {
    [_mm512_cvtepi32_pd(_mm512_castsi512_si256(v)), _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(v))]
}

/// The k kernel (see the module doc): `S` by `FORM`, `S + M` one integer with `MERGE`.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn k_wide<const FORM: u8, const MERGE: bool, const T: usize>(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
    let words = <BlockQ8K as PanelBlock>::WORDS;
    let nb = wide_blocks::<BlockQ8K>(packed, K_BYTES, panel, T);
    // 4-weight steps per scale multiply, and scale multiplies per block.
    let steps = if FORM == BY_32 { 8 } else { 4 };
    let low = _mm512_set1_epi32(0xFFFF);
    let mut acc = [[_mm512_setzero_pd(); 2]; T];
    for b in 0..nb {
        // SAFETY (whole block): `wide_blocks` checked both slices: group block b is
        // K_BYTES at g (its fields at `k_a` / `k_b` / `k_q`), panel block b is WORDS · T
        // words at y.
        unsafe {
            let g = packed.as_ptr().add(b * K_BYTES);
            let y = panel.as_ptr().add(b * words * T);
            let mut s = [_mm512_setzero_si512(); T];
            for jj in 0..64 / steps {
                // The scale of the 16-weight sub-block the steps start in, as an i16 pair.
                let a = load64(g.add(k_a(WIDE_ROWS) + 64 * (jj * steps / 4)));
                let a = if FORM == BY_16_MADD { _mm512_and_si512(a, low) } else { _mm512_srai_epi32::<16>(a) };
                let mut w = [_mm512_setzero_si512(); 8];
                for (i, w) in w.iter_mut().enumerate().take(steps) {
                    *w = load64(g.add(k_q(WIDE_ROWS) + 64 * (jj * steps + i)));
                }
                for (t, s) in s.iter_mut().enumerate() {
                    let yt = y.add((K_HEAD + jj * steps) * T + t);
                    let mut x = _mm512_setzero_si512();
                    for (i, &wi) in w.iter().enumerate().take(steps) {
                        x = _mm512_dpbusd_epi32(x, wi, bcast(yt.add(i * T)));
                    }
                    *s = if FORM == BY_16_MADD { _mm512_dpwssd_epi32(*s, x, a) } else { _mm512_add_epi32(*s, _mm512_mullo_epi32(x, a)) };
                }
            }
            let mut m = [_mm512_setzero_si512(); T];
            for p in 0..K_HEAD - 1 {
                let bv = load64(g.add(k_b(WIDE_ROWS) + 64 * p));
                for (t, m) in m.iter_mut().enumerate() {
                    *m = _mm512_dpwssd_epi32(*m, bv, bcast(y.add((1 + p) * T + t)));
                }
            }
            let (d, mv) = (wide_ps(_mm512_loadu_ps(g.cast())), wide_ps(_mm512_loadu_ps(g.add(4 * WIDE_ROWS).cast())));
            for t in 0..T {
                fold_k::<MERGE>(&mut acc[t], (&d, &mv), *y.add(t), s[t], m[t]);
            }
        }
    }
    store_k(out, &acc);
}

/// `tile::k_fold` per row (`k_fold_merged` of `s + m` with `MERGE`), in two halves of 8;
/// `dy` is the activation scale's bits.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn fold_k<const MERGE: bool>(acc: &mut [__m512d; 2], (d, mv): (&[__m512d; 2], &[__m512d; 2]), dy: u32, s: __m512i, m: __m512i) {
    let dy = _mm512_set1_pd(f64::from(f32::from_bits(dy)));
    if MERGE {
        let sm = wide_epi32(_mm512_add_epi32(s, m));
        for h in 0..2 {
            acc[h] = _mm512_fmadd_pd(_mm512_mul_pd(d[h], dy), sm[h], acc[h]);
        }
    } else {
        let (sv, m2) = (wide_epi32(s), wide_epi32(m));
        for h in 0..2 {
            acc[h] = _mm512_fmadd_pd(_mm512_mul_pd(d[h], dy), sv[h], acc[h]);
            acc[h] = _mm512_fmadd_pd(_mm512_mul_pd(mv[h], dy), m2[h], acc[h]);
        }
    }
}

/// A k tile's rows, each rounded to f32 once.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn store_k(out: &mut [[f32; WIDE_ROWS]], acc: &[[__m512d; 2]]) {
    for (o, a) in out.iter_mut().zip(acc) {
        // SAFETY: `o` is 16 floats, two halves of 8.
        unsafe {
            _mm256_storeu_ps(o.as_mut_ptr(), _mm512_cvtpd_ps(a[0]));
            _mm256_storeu_ps(o.as_mut_ptr().add(8), _mm512_cvtpd_ps(a[1]));
        }
    }
}
