//! The repacks of [`super::repack_lanes`] on 512-bit vectors: the 16-row layouts of
//! [`super::vnni_wide`].

use core::arch::x86_64::*;

use super::repack_lanes::{repack_entries, Blocks, RepackLanes};
use crate::simd::wide::WIDE_ROWS;

repack_entries!(__m512i, 16, "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni");

// SAFETY (every function): the trait's.
impl RepackLanes<WIDE_ROWS> for __m512i {
    #[inline(always)]
    unsafe fn load(p: *const u8) -> Self {
        unsafe { _mm512_loadu_si512(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut u8) {
        unsafe { _mm512_storeu_si512(p.cast(), self) }
    }
    #[inline(always)]
    unsafe fn widen_f16(p: *const u8) -> Self {
        unsafe { _mm512_castps_si512(_mm512_cvtph_ps(_mm256_loadu_si256(p.cast()))) }
    }
    #[inline(always)]
    unsafe fn lanes(v: u32) -> Self {
        unsafe { _mm512_set1_epi32(v as i32) }
    }
    #[inline(always)]
    unsafe fn and(self, o: Self) -> Self {
        unsafe { _mm512_and_si512(self, o) }
    }
    #[inline(always)]
    unsafe fn or(self, o: Self) -> Self {
        unsafe { _mm512_or_si512(self, o) }
    }
    #[inline(always)]
    unsafe fn xor(self, o: Self) -> Self {
        unsafe { _mm512_xor_si512(self, o) }
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        unsafe { _mm512_sub_epi32(self, o) }
    }
    #[inline(always)]
    unsafe fn shl(self, n: i32) -> Self {
        unsafe { _mm512_sll_epi32(self, _mm_cvtsi32_si128(n)) }
    }
    #[inline(always)]
    unsafe fn shr(self, n: i32) -> Self {
        unsafe { _mm512_srl_epi32(self, _mm_cvtsi32_si128(n)) }
    }
    #[inline(always)]
    unsafe fn sar(self, n: i32) -> Self {
        unsafe { _mm512_sra_epi32(self, _mm_cvtsi32_si128(n)) }
    }
    #[inline(always)]
    unsafe fn splat_byte(self, i: usize) -> Self {
        unsafe {
            let lane = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0x0404_0404, 0x0808_0808, 0x0C0C_0C0C));
            _mm512_shuffle_epi8(self, _mm512_add_epi8(lane, _mm512_set1_epi8(i as i8)))
        }
    }
    #[inline(always)]
    unsafe fn pick(self, bit: Self, set: Self, clear: Self) -> Self {
        unsafe { _mm512_mask_blend_epi8(_mm512_test_epi8_mask(self, bit), clear, set) }
    }
    #[inline(always)]
    unsafe fn steps(blocks: &Blocks<WIDE_ROWS>, at: usize) -> [Self; 8] {
        unsafe { steps(blocks, at) }
    }
}

/// [`RepackLanes::steps`]. SAFETY (caller): 32 readable bytes there in each block.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn steps(blocks: &Blocks<WIDE_ROWS>, at: usize) -> [__m512i; 8] {
    // Rows r and r + 8 in one vector: an 8×8 transpose in each 256-bit half.
    let v: [__m512i; 8] = core::array::from_fn(|r| {
        // SAFETY: the caller's.
        unsafe {
            let lo = _mm256_loadu_si256(blocks[r].add(at).cast());
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), _mm256_loadu_si256(blocks[r + 8].add(at).cast()))
        }
    });
    // Per 128-bit lane l (dwords 4l..4l + 4): dword pairs of rows (i, i + 1), then
    // quadruples of rows (4h..4h + 4): `q[4h + c]` holds dword c of lanes' four rows.
    let p: [__m512i; 8] = core::array::from_fn(|i| {
        let (a, b) = (v[i / 2 * 2], v[i / 2 * 2 + 1]);
        if i % 2 == 0 { _mm512_unpacklo_epi32(a, b) } else { _mm512_unpackhi_epi32(a, b) }
    });
    let q: [__m512i; 8] = core::array::from_fn(|i| {
        let (h, c) = (i / 4 * 4, i % 4);
        let (a, b) = (p[h + c / 2], p[h + 2 + c / 2]);
        if c % 2 == 0 { _mm512_unpacklo_epi64(a, b) } else { _mm512_unpackhi_epi64(a, b) }
    });
    // Rows 0..4 beside 4..8 (and 8..12 beside 12..16): even lanes give dword c, odd c + 4.
    let (even, odd) = (_mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13), _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15));
    core::array::from_fn(|k| _mm512_permutex2var_epi64(q[k % 4], if k < 4 { even } else { odd }, q[4 + k % 4]))
}
