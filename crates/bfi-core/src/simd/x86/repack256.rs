//! The repacks of [`super::repack_lanes`] on 256-bit vectors: one 8-row half of a
//! [`super::wide256`] group.

use core::arch::x86_64::*;

use super::repack_lanes::{repack_entries, Blocks, RepackLanes};
use crate::simd::repack::GROUP_ROWS;

repack_entries!(__m256i, 8, "avx2,fma,f16c");

// SAFETY (every function): the trait's.
impl RepackLanes<GROUP_ROWS> for __m256i {
    #[inline(always)]
    unsafe fn load(p: *const u8) -> Self {
        unsafe { _mm256_loadu_si256(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut u8) {
        unsafe { _mm256_storeu_si256(p.cast(), self) }
    }
    #[inline(always)]
    unsafe fn widen_f16(p: *const u8) -> Self {
        unsafe { _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(p.cast()))) }
    }
    #[inline(always)]
    unsafe fn lanes(v: u32) -> Self {
        unsafe { _mm256_set1_epi32(v as i32) }
    }
    #[inline(always)]
    unsafe fn and(self, o: Self) -> Self {
        unsafe { _mm256_and_si256(self, o) }
    }
    #[inline(always)]
    unsafe fn or(self, o: Self) -> Self {
        unsafe { _mm256_or_si256(self, o) }
    }
    #[inline(always)]
    unsafe fn xor(self, o: Self) -> Self {
        unsafe { _mm256_xor_si256(self, o) }
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        unsafe { _mm256_sub_epi32(self, o) }
    }
    #[inline(always)]
    unsafe fn shl(self, n: i32) -> Self {
        unsafe { _mm256_sll_epi32(self, _mm_cvtsi32_si128(n)) }
    }
    #[inline(always)]
    unsafe fn shr(self, n: i32) -> Self {
        unsafe { _mm256_srl_epi32(self, _mm_cvtsi32_si128(n)) }
    }
    #[inline(always)]
    unsafe fn sar(self, n: i32) -> Self {
        unsafe { _mm256_sra_epi32(self, _mm_cvtsi32_si128(n)) }
    }
    #[inline(always)]
    unsafe fn splat_byte(self, i: usize) -> Self {
        unsafe {
            let lane = _mm256_broadcastsi128_si256(_mm_setr_epi32(0, 0x0404_0404, 0x0808_0808, 0x0C0C_0C0C));
            _mm256_shuffle_epi8(self, _mm256_add_epi8(lane, _mm256_set1_epi8(i as i8)))
        }
    }
    #[inline(always)]
    unsafe fn pick(self, bit: Self, set: Self, clear: Self) -> Self {
        unsafe { _mm256_blendv_epi8(clear, set, _mm256_cmpeq_epi8(_mm256_and_si256(self, bit), bit)) }
    }
    #[inline(always)]
    unsafe fn steps(blocks: &Blocks<GROUP_ROWS>, at: usize) -> [Self; 8] {
        unsafe { steps(blocks, at) }
    }
}

/// [`RepackLanes::steps`], an 8×8 transpose. SAFETY (caller): 32 readable bytes there in
/// each block.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn steps(blocks: &Blocks<GROUP_ROWS>, at: usize) -> [__m256i; 8] {
    // Pairs then quadruples of rows inside each 128-bit lane, so lane 0 holds dwords 0..4 and
    // lane 1 dwords 4..8: `quad(h)[c]` is dwords c and c + 4 of rows `h..h + 4`.
    let quad = |h: usize| {
        // SAFETY: the caller's.
        let [a, b, c, d] = core::array::from_fn(|r| unsafe { _mm256_loadu_si256(blocks[h + r].add(at).cast()) });
        let (ab, cd) = (_mm256_unpacklo_epi32(a, b), _mm256_unpacklo_epi32(c, d));
        let (ab2, cd2) = (_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d));
        [_mm256_unpacklo_epi64(ab, cd), _mm256_unpackhi_epi64(ab, cd), _mm256_unpacklo_epi64(ab2, cd2), _mm256_unpackhi_epi64(ab2, cd2)]
    };
    let (lo, hi) = (quad(0), quad(4));
    core::array::from_fn(|k| {
        let (a, b) = (lo[k % 4], hi[k % 4]);
        if k < 4 { _mm256_permute2x128_si256::<0x20>(a, b) } else { _mm256_permute2x128_si256::<0x31>(a, b) }
    })
}
