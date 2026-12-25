//! VNNI prefill group kernels: 8 repacked weight rows (`simd::repack`, the same step
//! layouts as the AVX2 kernels in [`super::group`]) × `T` tokens, with `VPDPBUSD`
//! (u8 × s8, four adjacent products summed into each i32 lane, no intermediate
//! saturation) in place of the AVX2 `maddubs` + `madd` pair. Each output is the AVX2
//! group kernel's bit for bit: the per-(row, token, block) integers are the same exact
//! i32, and the float epilogue is the AVX2 kernel's own (`group::q8_fold`,
//! `group::k_fold_block`), so the same IEEE operations run in the same order.
//!
//! - [`q8_group_avx_vnni`] (VEX ymm, `avxvnni`) and [`q8_group_avx512_vnni`] (EVEX zmm):
//!   the q8 layout (`Q8_0`, and also `Q1_0` / `PQ2_0` / `PTQ1_0`, whose codes repack into
//!   it). The zmm kernel takes two 4-weight steps (64 bytes, all 8 rows) per `vpdpbusd`.
//! - [`k_group_avx_vnni`] (VEX ymm) and [`k_group_avx512_vnni`] (EVEX ymm): the k layout
//!   (`Q4_K`, `Q5_K`, `Q6_K`). ymm on AVX-512 too: the K kernels are bound by the
//!   multiply pipes, Zen 4 runs a zmm op as two 256-bit halves, and a zmm form of an 8-row
//!   group would add two lane-crossing activation permutes per 16 weights.
//!
//! On AVX-512 VNNI these kernels take what [`super::vnni_wide`]'s 16-row groups leave (fewer
//! than 16 rows of a task): there 16 rows fill a zmm, so it needs no permute, and halves the
//! multiplies.
//!
//! # q8: the swapped offset form, and why it equals the AVX2 kernel
//!
//! The AVX2 kernel's lane `r` (row `r`) per block is `Σ_k |w_k| · sign(y_k, w_k)` over 32
//! weights; that is the exact `Σ w·y` whenever no `y_k = −128` meets a `w_k < 0` (see
//! `super::vnni`'s doc: its pair sums never saturate). Here the activations are the u8
//! operand, flipped once per (token, block): `y ⊕ 0x80 = y + 128 ∈ [0, 255]`, and the
//! weights stay the s8 operand (`−128` included), so
//! `Σ (y + 128)·w = Σ w·y + 128·Σ w`, exact in i32 (`|·| ≤ 32 · 255 · 128`). The
//! correction `128·Σ w` is per row, not per token: one `vpdpbusd(0x80, w)` per step and
//! block, shared by all `T` tokens, subtracted once per (token, block). So every lane is
//! the exact `Σ w·y` for every input; for activations in `±127` (all the quantizer
//! produces) that is the AVX2 lane, and then the float fold makes the outputs equal bit
//! for bit. Step `k` reads its 4 activation bytes from the flipped register with one
//! `vpermd` (no broadcast load, no per-step xor).
//!
//! # k: unsigned weights, no offset
//!
//! The AVX2 kernel's `S` lane `r` is `Σ_j a_j · X_j`, `X_j = Σ_{16 weights} u·y`, exactly
//! (the i16 sums `lo`, `hi` of four products are ≤ 4·63·128, and `SUM4`'s `lo + hi` of
//! eight is ≤ 8·31·128, both inside i16; `madd` by `(a_j, a_j)` is exact in i32). Here
//! `u ∈ [0, 63]` is already the u8 operand, so `vpdpbusd` forms `X` with no offset and no
//! saturation, and `vpmulld` by `a_j` (the high copy of the layout's i16 pair, sign
//! extended) gives `a_j · X_j` exactly (`|·| ≤ 128 · 32 · 63 · 128 < 2³¹`). Exact for
//! every activation byte, `−128` included, as is the AVX2 kernel.
//! `PAIR` (`Q4_K`, `Q5_K`): both 16-weight halves of a 32-weight sub-block carry the same
//! scale (`bfi_gguf::unpack_q4_k` / `unpack_q5_k` write `a[j] = sc[j / 2]`), so
//! `a_{2i}·X_{2i} + a_{2i+1}·X_{2i+1} = a_{2i}·(X_{2i} + X_{2i+1})`: one multiply per 32
//! weights. `M` (the offsets) and the f64 fold are the AVX2 kernel's helpers.
//!
//! # Why there is no k-mask `Q1_0` group kernel
//!
//! The q8 group layout holds `Q1_0` as expanded ±1 code bytes (288 bytes per 32 weights ×
//! 8 rows), not the 32-bit weight words, so a mask kernel would first need its own
//! bit-packed repack layout (`simd::repack`), and on these bytes a mask select costs the
//! same as the `vpdpbusd` it would feed. [`q8_group_avx512_vnni`] serves `Q1_0` exactly
//! as it is (codes in ±1, any activation).

use core::arch::x86_64::*;

use super::group::{bcast4, k_fold_block, k_mins, k_store, q8_fold, q8_store};
use super::load32;
use super::vnni::{Dpbusd, Evex, Vex};
use crate::simd::act::{BlockQ8K, BlockQ8_0};
use crate::simd::repack::{GROUP_BLOCK_BYTES, GROUP_ELEMS, GROUP_ROWS, K_A, K_GROUP_BYTES, K_Q};
use crate::simd::tile::kernel_blocks;

/// 4-weight steps per 32-weight q8 sub-block.
const STEPS: usize = GROUP_ELEMS / 4;
/// 16-weight sub-blocks per k group block (`QK_K / 16`).
const K_SUBS: usize = 16;

/// The q8 group kernel on ymm `vpdpbusd` of encoding `D` (see the module doc).
/// SAFETY (caller): AVX2 + FMA + F16C and `D`'s features are enabled in the calling body.
#[inline(always)]
unsafe fn q8_body<D: Dpbusd, const T: usize>(
    packed: &[u8],
    xs: &[BlockQ8_0],
    stride: usize,
    out: &mut [[f32; GROUP_ROWS]],
) {
    let nb = kernel_blocks("group", packed, GROUP_BLOCK_BYTES, 1, xs, stride, T);
    // SAFETY (whole body): the caller enables the features; every pointer is inside its
    // 288-byte group block (8 f32 scales, then 8 steps of 32 bytes) or its token's
    // 32-byte activation block, both bounds-checked by the slicing.
    unsafe {
        let flip = _mm256_set1_epi8(i8::MIN);
        let mut acc = [_mm256_setzero_ps(); T];
        for b in 0..nb {
            let p = packed[b * GROUP_BLOCK_BYTES..].as_ptr();
            // Each token's 32 activation bytes as the u8 `y + 128`.
            let mut y = [_mm256_setzero_si256(); T];
            for (t, y) in y.iter_mut().enumerate() {
                *y = _mm256_xor_si256(load32(xs[t * stride + b].qs.as_ptr().cast()), flip);
            }
            // Lane r: 128 · Σ w of row r (all tokens); `sum[t]`: Σ (y + 128) · w.
            let mut corr = _mm256_setzero_si256();
            let mut sum = [_mm256_setzero_si256(); T];
            for k in 0..STEPS {
                let w = load32(p.add(GROUP_ROWS * 4 + 32 * k));
                corr = D::dpbusd(corr, flip, w);
                let idx = _mm256_set1_epi32(k as i32);
                for (s, &yt) in sum.iter_mut().zip(&y) {
                    *s = D::dpbusd(*s, _mm256_permutevar8x32_epi32(yt, idx), w);
                }
            }
            for s in &mut sum {
                *s = _mm256_sub_epi32(*s, corr);
            }
            q8_fold(p, core::array::from_fn(|t| xs[t * stride + b].d), &sum, &mut acc);
        }
        q8_store(&acc, 0, out);
    }
}

/// The q8 group on AVX-VNNI (VEX ymm). SAFETY (caller): `vnni::avx_vnni()` held.
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub(super) unsafe fn q8_group_avx_vnni<const T: usize>(
    packed: &[u8],
    xs: &[BlockQ8_0],
    stride: usize,
    out: &mut [[f32; GROUP_ROWS]],
) {
    // SAFETY: forwarded from the caller; the features are on in this body.
    unsafe { q8_body::<Vex, T>(packed, xs, stride, out) }
}

/// Step pairs per q8 sub-block (one zmm of weights each).
const PAIRS: usize = STEPS / 2;

/// A zmm's two 8-lane halves added: lane `r` + lane `r + 8`, exactly.
/// SAFETY (caller): AVX-512F enabled in the calling body.
#[inline(always)]
unsafe fn halves(v: __m512i) -> __m256i {
    // SAFETY: the caller enables AVX-512F (and with it AVX2).
    unsafe { _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v)) }
}

/// The q8 group on AVX-512 VNNI with zmm: per `vpdpbusd`, steps `2q` (lanes 0..8) and
/// `2q + 1` (lanes 8..16) of all 8 rows, the activation dwords `2q` / `2q + 1` placed in
/// those halves by one `vpermd`; the two halves add exactly into each row's lane at the
/// end of the block. Otherwise [`q8_body`]'s operations.
/// SAFETY (caller): `vnni::avx512_vnni()` held.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn q8_group_avx512_vnni<const T: usize>(
    packed: &[u8],
    xs: &[BlockQ8_0],
    stride: usize,
    out: &mut [[f32; GROUP_ROWS]],
) {
    let nb = kernel_blocks("group", packed, GROUP_BLOCK_BYTES, 1, xs, stride, T);
    // SAFETY (whole body): the features are on; every pointer is inside its 288-byte
    // group block (8 f32 scales, then 4 step pairs of 64 bytes) or its token's 32-byte
    // activation block, both bounds-checked by the slicing.
    unsafe {
        let flip = _mm256_set1_epi8(i8::MIN);
        let flip_z = _mm512_set1_epi8(i8::MIN);
        // Pair q's activation lanes: dword 2q in lanes 0..8, dword 2q + 1 in lanes 8..16.
        let mut idx = [_mm512_setzero_si512(); PAIRS];
        for (q, v) in idx.iter_mut().enumerate() {
            let k = 2 * q as i32;
            *v = _mm512_inserti64x4::<1>(_mm512_set1_epi32(k), _mm256_set1_epi32(k + 1));
        }
        let mut acc = [_mm256_setzero_ps(); T];
        for b in 0..nb {
            let p = packed[b * GROUP_BLOCK_BYTES..].as_ptr();
            // The flipped activations in lanes 0..8 (only those are indexed).
            let mut y = [_mm512_setzero_si512(); T];
            for (t, y) in y.iter_mut().enumerate() {
                let v = _mm256_xor_si256(load32(xs[t * stride + b].qs.as_ptr().cast()), flip);
                *y = _mm512_castsi256_si512(v);
            }
            let mut corr = _mm512_setzero_si512();
            let mut sum = [_mm512_setzero_si512(); T];
            for (q, &iq) in idx.iter().enumerate() {
                let w = _mm512_loadu_si512(p.add(GROUP_ROWS * 4 + 64 * q).cast());
                corr = _mm512_dpbusd_epi32(corr, flip_z, w);
                for (s, &yt) in sum.iter_mut().zip(&y) {
                    *s = _mm512_dpbusd_epi32(*s, _mm512_permutexvar_epi32(iq, yt), w);
                }
            }
            let corr = halves(corr);
            let mut s8 = [_mm256_setzero_si256(); T];
            for (s, &z) in s8.iter_mut().zip(&sum) {
                *s = _mm256_sub_epi32(halves(z), corr);
            }
            q8_fold(p, core::array::from_fn(|t| xs[t * stride + b].d), &s8, &mut acc);
        }
        q8_store(&acc, 0, out);
    }
}

/// The k group kernel on ymm `vpdpbusd` of encoding `D` (see the module doc). `PAIR`:
/// one scale per 32 weights (`Q4_K`, `Q5_K`); `MERGE`: `S + M` as one integer (`Q6_K`).
/// SAFETY (caller): AVX2 + FMA + F16C and `D`'s features are enabled in the calling body.
#[inline(always)]
unsafe fn k_body<D: Dpbusd, const PAIR: bool, const MERGE: bool, const T: usize>(
    packed: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [[f32; GROUP_ROWS]],
) {
    let nb = kernel_blocks("group", packed, K_GROUP_BYTES, 1, xs, stride, T);
    // 16-weight sub-blocks per scale multiply, and 4-weight steps per scale.
    let per = if PAIR { 2 } else { 1 };
    // SAFETY (whole body): the caller enables the features; sub-block j's scales at
    // K_A + 32j and its steps at K_Q + 128j.. are inside the 2880-byte group block, and
    // activation bytes [16j, 16j + 16·per) inside the token's 256.
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut acc = [[_mm256_setzero_pd(); 2]; T];
        for b in 0..nb {
            let g = packed[b * K_GROUP_BYTES..].as_ptr();
            let mut s = [zero; T];
            for jj in 0..K_SUBS / per {
                let j = jj * per;
                // Row r's scale as i32: the high copy of its i16 pair, sign extended.
                let a = _mm256_srai_epi32::<16>(load32(g.add(K_A + 32 * j)));
                let q = g.add(K_Q + 128 * j);
                let mut w = [zero; 8];
                for (i, w) in w.iter_mut().enumerate().take(4 * per) {
                    *w = load32(q.add(32 * i));
                }
                for (t, s) in s.iter_mut().enumerate() {
                    let y = xs[t * stride + b].qs.as_ptr();
                    let mut x = zero;
                    for (i, &wi) in w.iter().enumerate().take(4 * per) {
                        x = D::dpbusd(x, wi, bcast4(y.add(16 * j + 4 * i)));
                    }
                    *s = _mm256_add_epi32(*s, _mm256_mullo_epi32(x, a));
                }
            }
            let m = k_mins::<T>(g, |pr, t| xs[t * stride + b].bsums.as_ptr().add(2 * pr).cast());
            k_fold_block::<MERGE, T>(g, core::array::from_fn(|t| xs[t * stride + b].d), &s, &m, &mut acc);
        }
        k_store(&acc, 0, out);
    }
}

/// The k group on AVX-VNNI (VEX ymm). SAFETY (caller): `vnni::avx_vnni()` held.
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub(super) unsafe fn k_group_avx_vnni<const PAIR: bool, const MERGE: bool, const T: usize>(
    packed: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [[f32; GROUP_ROWS]],
) {
    // SAFETY: forwarded from the caller; the features are on in this body.
    unsafe { k_body::<Vex, PAIR, MERGE, T>(packed, xs, stride, out) }
}

/// The k group on AVX-512 VNNI (EVEX ymm, 32 registers). SAFETY (caller):
/// `vnni::avx512_vnni()` held.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn k_group_avx512_vnni<const PAIR: bool, const MERGE: bool, const T: usize>(
    packed: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [[f32; GROUP_ROWS]],
) {
    // SAFETY: forwarded from the caller; the features are on in this body.
    unsafe { k_body::<Evex, PAIR, MERGE, T>(packed, xs, stride, out) }
}

#[cfg(test)]
#[path = "vnni_group_tests.rs"]
mod tests;
