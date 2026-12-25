//! The 16-row groups (`crate::simd::wide`) on 256-bit vectors, for CPUs without AVX-512 VNNI:
//! AVX2 ([`AVX2`]) and AVX-VNNI ([`AVX_VNNI`]). A group is two 8-row halves, each in the step
//! layout of `simd::repack` (after ik_llama.cpp's interleaved `_r8` rows, see
//! `THIRD_PARTY_NOTICES`). Against the 8-row kernels of [`super::group`] the activations come
//! from one interleaved panel instead of a row per token, a weight vector meets up to 8
//! tokens per load, and the products need fewer instructions:
//!
//! - **q8**, how 4 weights and 4 activations become a lane's sum ([`Q8Dot`]):
//!   [`Signed`] (`Q8_0` on AVX2) is the 8-row kernel's `|w| · sign(y, w)`, widened per step;
//!   [`PlusOne`] (codes in −1..=2, on AVX2) stores `w + 1`, unsigned, so there is no sign to
//!   move and the i16 sums of a whole block (≤ 8·2·3·127) are widened once;
//!   [`Plus128`] (AVX-VNNI) stores `w + 128` for `vpdpbusd`.
//!   A sum of offset codes is corrected by the panel's `−128·Σy`, exactly.
//! - **k** ([`KDot`]): `X = Σ u·y` over as many steps as stay exact, then one multiply by the
//!   scale they share. On AVX2 ([`Pairs`]) the i16 pair sums hold 8 steps of `Q4_K`
//!   (≤ 8·2·15·128 = 30720), 4 of `Q5_K` (≤ 31744) and 2 of `Q6_K` (≤ 32256), and the scale's
//!   `madd` widens them too. On AVX-VNNI `X` is an i32: [`VnniMadd`] multiplies it as an i16
//!   (`Q4_K`, 4 steps: ≤ 30720), [`VnniMul`] with `vpmulld`.
//!
//! Each lane is the 1-row tile's exact integer and the folds are the 8-row kernels' own
//! (`group::{q8_fold, k_mins, k_fold_block}`), so the outputs are the tile's bit for bit.

use core::arch::x86_64::*;
use core::marker::PhantomData;

use super::group::{bcast4, k_fold_block, k_mins, k_store, q8_fold, q8_store};
use super::{load32, repack256};
use super::vnni::{Dpbusd, Vex};
use super::vnni_wide::repack_u8;
use crate::simd::act::{BlockQ8K, BlockQ8_0};
use crate::simd::repack::{put_steps, repack_codes_as, GROUP_BLOCK_BYTES, GROUP_ELEMS, GROUP_ROWS, K_A, K_GROUP_BYTES, K_Q};
use crate::simd::wide::{halves, wide_blocks, PanelBlock, WideGroup, K_HEAD, Q8_HEAD, WIDE_ROWS};
use bfi_gguf::{
    pq2_0_codes, ptq1_0_codes, CodesFn, BLOCK_PQ2_0_BYTES, BLOCK_PTQ1_0_BYTES, QK_K, QK_PQ2_0, QK_PTQ1_0, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0,
};

/// Tokens per register tile of the tables' kernels.
const Q8_TOKENS: usize = 8;
const K_TOKENS: usize = 8;

/// The AVX2 groups. SAFETY of both tables: `super::PREFILL` names each beside its check.
pub(super) static AVX2: [WideGroup; 7] = [
    WideGroup { type_id: TYPE_Q8_0, repack: |r, o| halves(|r, o| unsafe { repack256::q8_0(r, 0, o) }, r, o), dot: avx2::<Q8<Signed>, Q8_TOKENS>, group_bytes: <Q8<Signed> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_Q1_0, repack: |r, o| halves(|r, o| unsafe { repack256::q1_0(r, 1, o) }, r, o), dot: avx2::<Q8<PlusOne>, Q8_TOKENS>, group_bytes: <Q8<Signed> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_PQ2_0, repack: |r, o| halves(|r, o| plus_one(r, BLOCK_PQ2_0_BYTES, QK_PQ2_0, pq2_0_codes, o), r, o), dot: avx2::<Q8<PlusOne>, Q8_TOKENS>, group_bytes: <Q8<Signed> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_PTQ1_0, repack: |r, o| halves(|r, o| plus_one(r, BLOCK_PTQ1_0_BYTES, QK_PTQ1_0, ptq1_0_codes, o), r, o), dot: avx2::<Q8<PlusOne>, Q8_TOKENS>, group_bytes: <Q8<Signed> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_Q4_K, repack: |r, o| halves(|r, o| unsafe { repack256::q4_k(r, o) }, r, o), dot: avx2::<K<Pairs<8>, false>, K_TOKENS>, group_bytes: <K<VnniMadd, false> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_Q5_K, repack: |r, o| halves(|r, o| unsafe { repack256::q5_k(r, o) }, r, o), dot: avx2::<K<Pairs<4>, false>, K_TOKENS>, group_bytes: <K<VnniMadd, false> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_Q6_K, repack: |r, o| halves(|r, o| unsafe { repack256::q6_k(r, o) }, r, o), dot: avx2::<K<Pairs<2>, true>, K_TOKENS>, group_bytes: <K<VnniMadd, false> as WideTile>::BYTES },
];

/// The AVX-VNNI groups.
pub(super) static AVX_VNNI: [WideGroup; 7] = [
    WideGroup { type_id: TYPE_Q8_0, repack: |r, o| halves(|r, o| unsafe { repack256::q8_0(r, 128, o) }, r, o), dot: avx_vnni::<Q8<Plus128>, Q8_TOKENS>, group_bytes: <Q8<Signed> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_Q1_0, repack: |r, o| halves(|r, o| unsafe { repack256::q1_0(r, 128, o) }, r, o), dot: avx_vnni::<Q8<Plus128>, Q8_TOKENS>, group_bytes: <Q8<Signed> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_PQ2_0, repack: |r, o| halves(|r, o| repack_u8::<GROUP_ROWS>(r, BLOCK_PQ2_0_BYTES, QK_PQ2_0, pq2_0_codes, o), r, o), dot: avx_vnni::<Q8<Plus128>, Q8_TOKENS>, group_bytes: <Q8<Signed> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_PTQ1_0, repack: |r, o| halves(|r, o| repack_u8::<GROUP_ROWS>(r, BLOCK_PTQ1_0_BYTES, QK_PTQ1_0, ptq1_0_codes, o), r, o), dot: avx_vnni::<Q8<Plus128>, Q8_TOKENS>, group_bytes: <Q8<Signed> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_Q4_K, repack: |r, o| halves(|r, o| unsafe { repack256::q4_k(r, o) }, r, o), dot: avx_vnni::<K<VnniMadd, false>, K_TOKENS>, group_bytes: <K<VnniMadd, false> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_Q5_K, repack: |r, o| halves(|r, o| unsafe { repack256::q5_k(r, o) }, r, o), dot: avx_vnni::<K<VnniMul<8>, false>, K_TOKENS>, group_bytes: <K<VnniMadd, false> as WideTile>::BYTES },
    WideGroup { type_id: TYPE_Q6_K, repack: |r, o| halves(|r, o| unsafe { repack256::q6_k(r, o) }, r, o), dot: avx_vnni::<K<VnniMul<4>, true>, K_TOKENS>, group_bytes: <K<VnniMadd, false> as WideTile>::BYTES },
];

/// 8 rows of a format whose codes are at least −1, each stored as the unsigned `w + 1`.
pub(super) fn plus_one(rows: &[&[u8]], block_bytes: usize, block_elems: usize, codes: CodesFn, out: &mut [u8]) {
    fn put(dst: &mut [u8], r: usize, v: &[u8]) {
        let v: [u8; GROUP_ELEMS] = core::array::from_fn(|i| v[i].wrapping_add(1));
        put_steps::<GROUP_ROWS>(dst, r, &v);
    }
    repack_codes_as::<GROUP_ROWS>(rows, block_bytes, block_elems, codes, put, out)
}

/// A lane's sum over a q8 block. SAFETY (every function, caller): the implementor's features
/// are enabled in the calling body.
pub(super) trait Q8Dot {
    /// What [`Q8Dot::step`] needs of a weight vector besides itself.
    unsafe fn aux(w: __m256i) -> __m256i;
    /// `sum` plus the products of 4 weights and 4 activations per lane.
    unsafe fn step(sum: __m256i, w: __m256i, aux: __m256i, y: __m256i) -> __m256i;
    /// The exact `Σ w·y` of the block; `offset` is `−128 · Σ y`.
    unsafe fn finish(sum: __m256i, offset: __m256i) -> __m256i;
}

/// The signed codes themselves; the quantizer gives no activation of −128.
pub(super) struct Signed;
impl Q8Dot for Signed {
    #[inline(always)]
    unsafe fn aux(w: __m256i) -> __m256i {
        unsafe { _mm256_abs_epi8(w) }
    }
    #[inline(always)]
    unsafe fn step(sum: __m256i, w: __m256i, aux: __m256i, y: __m256i) -> __m256i {
        unsafe { _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(aux, _mm256_sign_epi8(y, w)), _mm256_set1_epi16(1))) }
    }
    #[inline(always)]
    unsafe fn finish(sum: __m256i, _: __m256i) -> __m256i {
        sum
    }
}

/// Codes stored as `w + 1 ∈ [0, 3]`; the running sums are i16 pairs.
pub(super) struct PlusOne;
impl Q8Dot for PlusOne {
    #[inline(always)]
    unsafe fn aux(w: __m256i) -> __m256i {
        w
    }
    #[inline(always)]
    unsafe fn step(sum: __m256i, w: __m256i, _: __m256i, y: __m256i) -> __m256i {
        unsafe { _mm256_add_epi16(sum, _mm256_maddubs_epi16(w, y)) }
    }
    #[inline(always)]
    unsafe fn finish(sum: __m256i, offset: __m256i) -> __m256i {
        unsafe { _mm256_add_epi32(_mm256_madd_epi16(sum, _mm256_set1_epi16(1)), _mm256_srai_epi32::<7>(offset)) }
    }
}

/// Codes stored as `w + 128 ∈ [0, 255]`, on `vpdpbusd`.
pub(super) struct Plus128;
impl Q8Dot for Plus128 {
    #[inline(always)]
    unsafe fn aux(w: __m256i) -> __m256i {
        w
    }
    #[inline(always)]
    unsafe fn step(sum: __m256i, w: __m256i, _: __m256i, y: __m256i) -> __m256i {
        unsafe { Vex::dpbusd(sum, w, y) }
    }
    #[inline(always)]
    unsafe fn finish(sum: __m256i, offset: __m256i) -> __m256i {
        unsafe { _mm256_add_epi32(sum, offset) }
    }
}

/// A lane's scaled sum over a k block. SAFETY (every function, caller): as [`Q8Dot`].
pub(super) trait KDot {
    /// Steps of 4 weights one scale multiply covers; they share a scale.
    const STEPS: usize;
    /// `x` plus the products of 4 codes and 4 activations per lane.
    unsafe fn step(x: __m256i, w: __m256i, y: __m256i) -> __m256i;
    /// `s + a · X`, `a` an i16 pair of the scale twice.
    unsafe fn scaled(s: __m256i, x: __m256i, a: __m256i) -> __m256i;
}

/// AVX2: `X` as a pair of i16 halves.
pub(super) struct Pairs<const STEPS: usize>;
impl<const STEPS: usize> KDot for Pairs<STEPS> {
    const STEPS: usize = STEPS;
    #[inline(always)]
    unsafe fn step(x: __m256i, w: __m256i, y: __m256i) -> __m256i {
        unsafe { _mm256_add_epi16(x, _mm256_maddubs_epi16(w, y)) }
    }
    #[inline(always)]
    unsafe fn scaled(s: __m256i, x: __m256i, a: __m256i) -> __m256i {
        unsafe { _mm256_add_epi32(s, _mm256_madd_epi16(x, a)) }
    }
}

/// AVX-VNNI, an `X` that fits i16: the pair `(a, 0)` takes its low half and drops its sign.
pub(super) struct VnniMadd;
impl KDot for VnniMadd {
    const STEPS: usize = 4;
    #[inline(always)]
    unsafe fn step(x: __m256i, w: __m256i, y: __m256i) -> __m256i {
        unsafe { Vex::dpbusd(x, w, y) }
    }
    #[inline(always)]
    unsafe fn scaled(s: __m256i, x: __m256i, a: __m256i) -> __m256i {
        unsafe { _mm256_dpwssd_avx_epi32(s, x, _mm256_and_si256(a, _mm256_set1_epi32(0xFFFF))) }
    }
}

/// AVX-VNNI, any `X`.
pub(super) struct VnniMul<const STEPS: usize>;
impl<const STEPS: usize> KDot for VnniMul<STEPS> {
    const STEPS: usize = STEPS;
    #[inline(always)]
    unsafe fn step(x: __m256i, w: __m256i, y: __m256i) -> __m256i {
        unsafe { Vex::dpbusd(x, w, y) }
    }
    #[inline(always)]
    unsafe fn scaled(s: __m256i, x: __m256i, a: __m256i) -> __m256i {
        unsafe { _mm256_add_epi32(s, _mm256_mullo_epi32(x, _mm256_srai_epi32::<16>(a))) }
    }
}

/// One format family's register tile.
pub(super) trait WideTile {
    type Block: PanelBlock;
    /// Bytes of a group block, both halves.
    const BYTES: usize;
    /// `T` tokens of a half. SAFETY (caller): as [`Q8Dot`]; `at` lies in a call's checked slices.
    unsafe fn tile<const T: usize>(at: &Tile, out: &mut [[f32; WIDE_ROWS]]);
}

/// Where a tile is: a half's group blocks, and its tokens in the panel.
pub(super) struct Tile {
    packed: *const u8,
    blocks: usize,
    /// The panel, and how many tokens it interleaves.
    panel: *const u32,
    tokens: usize,
    /// The tile's first token and the half's first row.
    t0: usize,
    row: usize,
}

impl Tile {
    /// The tile's first token's word `i` of block `b`; its next tokens' follow. SAFETY
    /// (caller): the word is in the panel.
    #[inline(always)]
    unsafe fn word<B: PanelBlock>(&self, b: usize, i: usize) -> *const u32 {
        // SAFETY: the caller's.
        unsafe { self.panel.add((b * B::WORDS + i) * self.tokens + self.t0) }
    }
}

/// q8 groups over [`Q8Dot`] `D`.
pub(super) struct Q8<D>(PhantomData<D>);
impl<D: Q8Dot> WideTile for Q8<D> {
    type Block = BlockQ8_0;
    const BYTES: usize = 2 * GROUP_BLOCK_BYTES;
    #[inline(always)]
    unsafe fn tile<const T: usize>(at: &Tile, out: &mut [[f32; WIDE_ROWS]]) {
        // SAFETY (whole body): the caller's; a group block is 8 f32 scales, then 8 steps of
        // 32 bytes, and a panel block Q8_HEAD words, then 8 of codes, per token.
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            for b in 0..at.blocks {
                let p = at.packed.add(b * GROUP_BLOCK_BYTES);
                let mut sum = [_mm256_setzero_si256(); T];
                for k in 0..GROUP_ELEMS / 4 {
                    let w = load32(p.add(4 * GROUP_ROWS + 32 * k));
                    let (aux, y) = (D::aux(w), at.word::<BlockQ8_0>(b, Q8_HEAD + k));
                    for (t, s) in sum.iter_mut().enumerate() {
                        *s = D::step(*s, w, aux, bcast4(y.add(t).cast()));
                    }
                }
                let offsets = at.word::<BlockQ8_0>(b, 1);
                for (t, s) in sum.iter_mut().enumerate() {
                    *s = D::finish(*s, bcast4(offsets.add(t).cast()));
                }
                let dy = at.word::<BlockQ8_0>(b, 0);
                q8_fold(p, core::array::from_fn(|t| f32::from_bits(*dy.add(t))), &sum, &mut acc);
            }
            q8_store(&acc, at.row, out);
        }
    }
}

/// k groups over [`KDot`] `D`; `MERGE` as in `super::group`.
pub(super) struct K<D, const MERGE: bool>(PhantomData<D>);
impl<D: KDot, const MERGE: bool> WideTile for K<D, MERGE> {
    type Block = BlockQ8K;
    const BYTES: usize = 2 * K_GROUP_BYTES;
    #[inline(always)]
    unsafe fn tile<const T: usize>(at: &Tile, out: &mut [[f32; WIDE_ROWS]]) {
        // SAFETY (whole body): the caller's; a group block holds its 16 scale vectors at
        // K_A and 64 steps at K_Q, a panel block the scale, 8 sum pairs and 64 code words
        // per token.
        unsafe {
            let mut acc = [[_mm256_setzero_pd(); 2]; T];
            for b in 0..at.blocks {
                let g = at.packed.add(b * K_GROUP_BYTES);
                let mut s = [_mm256_setzero_si256(); T];
                for first in (0..QK_K / 4).step_by(D::STEPS) {
                    let mut x = [_mm256_setzero_si256(); T];
                    for k in first..first + D::STEPS {
                        let (w, y) = (load32(g.add(K_Q + 32 * k)), at.word::<BlockQ8K>(b, K_HEAD + k));
                        for (t, x) in x.iter_mut().enumerate() {
                            *x = D::step(*x, w, bcast4(y.add(t).cast()));
                        }
                    }
                    // The scale of the 16 weights the steps start in, which they share.
                    let a = load32(g.add(K_A + 32 * (first / 4)));
                    for (s, &x) in s.iter_mut().zip(&x) {
                        *s = D::scaled(*s, x, a);
                    }
                }
                let m = k_mins::<T>(g, |pair, t| at.word::<BlockQ8K>(b, 1 + pair).add(t).cast());
                let dy = at.word::<BlockQ8K>(b, 0);
                k_fold_block::<MERGE, T>(g, core::array::from_fn(|t| f32::from_bits(*dy.add(t))), &s, &m, &mut acc);
            }
            k_store(&acc, at.row, out);
        }
    }
}

/// Every tile of a call, `W` tokens wide. SAFETY (caller): as [`WideTile::tile`]'s features.
#[inline(always)]
unsafe fn tiles<G: WideTile, const W: usize>(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
    let (tokens, half) = (out.len(), packed.len() / 2);
    let blocks = wide_blocks::<G::Block>(packed, G::BYTES, panel, tokens);
    for (h, packed) in packed.chunks_exact(half.max(1)).enumerate() {
        for (i, out) in out.chunks_mut(W).enumerate() {
            let at = Tile { packed: packed.as_ptr(), blocks, panel: panel.as_ptr(), tokens, t0: i * W, row: h * GROUP_ROWS };
            // SAFETY: the caller's features; `wide_blocks` checked both slices.
            unsafe {
                match out.len() {
                    1 => G::tile::<1>(&at, out),
                    2 => G::tile::<2>(&at, out),
                    3 => G::tile::<3>(&at, out),
                    4 => G::tile::<4>(&at, out),
                    5 => G::tile::<5>(&at, out),
                    6 => G::tile::<6>(&at, out),
                    7 => G::tile::<7>(&at, out),
                    8 => G::tile::<8>(&at, out),
                    n => panic!("wide tile of {n} tokens"),
                }
            }
        }
    }
}

/// A [`crate::simd::wide::WideFn`]: [`tiles`] compiled with `$features`.
macro_rules! wide_entry {
    ($name:ident, $features:literal) => {
        fn $name<G: WideTile, const W: usize>(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
            #[target_feature(enable = $features)]
            fn run<G: WideTile, const W: usize>(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
                // SAFETY: the features are on.
                unsafe { tiles::<G, W>(packed, panel, out) }
            }
            // SAFETY: only the table behind the features' check, and tests that made it, hold
            // this entry.
            unsafe { run::<G, W>(packed, panel, out) }
        }
    };
}
wide_entry!(avx2, "avx2,fma,f16c");
wide_entry!(avx_vnni, "avx2,fma,f16c,avxvnni");

#[cfg(test)]
#[path = "wide256_tests.rs"]
mod tests;
