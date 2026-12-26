//! AVX-512 repacks into the 16-row layouts of [`super::vnni_wide`]
//! (after ik_llama.cpp's `_r8` rows, see `THIRD_PARTY_NOTICES`): the bytes of its
//! scalar layout functions (`repack_u8`, `repack::repack_k::<16>`), which stay the
//! reference.
//!
//! The order of work is what makes them cheap: 32 packed bytes of each of the 16 rows are
//! transposed as 4-byte units ([`steps`], 8 vectors), and only then are nibbles and high
//! bits split, 64 codes per instruction, so a 4-bit row is shuffled once per two weights.
//! A `Q4_K` block's low nibbles are weights `64g..64g + 32` and its high ones the next 32,
//! so every split vector is one step of the layout as it stands.

use core::arch::x86_64::*;

use crate::simd::repack::{k_a, k_b, k_bytes, k_m, k_q};
use crate::simd::wide::WIDE_ROWS;
use bfi_gguf::{unpack_scale_min_k4, BLOCK_Q1_0_BYTES, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES, QK1_0, QK8_0};

/// Bytes of a wide q8 group block: 16 f32 scales, then 8 steps of 64 code bytes.
pub(super) const Q8_BYTES: usize = WIDE_ROWS * 4 + WIDE_ROWS * QK8_0;
pub(super) const K_BYTES: usize = k_bytes(WIDE_ROWS);

/// The 16 rows' block `b`, each checked to lie inside its row.
pub(super) type Blocks = [*const u8; WIDE_ROWS];
/// Each row's 8 scales and 8 mins, unpacked from its 12 bytes.
type ScalesMins = [([u8; 8], [u8; 8]); WIDE_ROWS];

/// `f(blocks, group block)` for every block of 16 equal rows; `out` is `out_bytes` a block.
#[inline(always)]
pub(super) fn each_block(rows: &[&[u8]], block_bytes: usize, out_bytes: usize, out: &mut [u8], mut f: impl FnMut(&Blocks, &mut [u8])) {
    assert_eq!(rows.len(), WIDE_ROWS, "a wide group is {WIDE_ROWS} rows");
    let nb = rows[0].len() / block_bytes;
    assert!(rows.iter().all(|r| r.len() == nb * block_bytes) && out.len() == nb * out_bytes, "repack: rows of {} B into {} B", rows[0].len(), out.len());
    for (b, g) in out.chunks_exact_mut(out_bytes).enumerate() {
        f(&core::array::from_fn(|r| rows[r][b * block_bytes..][..block_bytes].as_ptr()), g);
    }
}

/// Little-endian dword at byte `at` of every block, one per lane.
/// SAFETY (caller): 4 readable bytes there in each.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn dwords(blocks: &Blocks, at: usize) -> __m512i {
    // SAFETY: the caller's.
    let v: [u32; WIDE_ROWS] = core::array::from_fn(|r| unsafe { blocks[r].add(at).cast::<u32>().read_unaligned() });
    // SAFETY: `v` is 64 bytes.
    unsafe { _mm512_loadu_si512(v.as_ptr().cast()) }
}

/// The f16 at byte `at` of every block, widened. SAFETY (caller): 2 readable bytes there.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn f16s(blocks: &Blocks, at: usize) -> __m512 {
    // SAFETY: the caller's.
    let v: [u16; WIDE_ROWS] = core::array::from_fn(|r| unsafe { blocks[r].add(at).cast::<u16>().read_unaligned() });
    // SAFETY: `v` is 32 bytes.
    _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(v.as_ptr().cast()) })
}

/// Bytes `at..at + 32` of every block as 8 steps: dword `r` of step `k` is block `r`'s
/// dword `k`. SAFETY (caller): 32 readable bytes there in each block.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn steps(blocks: &Blocks, at: usize) -> [__m512i; 8] {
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

/// Store `v` at byte `at` of `g`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn put(g: &mut [u8], at: usize, v: __m512i) {
    // SAFETY: the 64 bytes are checked by the slice.
    unsafe { _mm512_storeu_si512(g[at..at + 64].as_mut_ptr().cast(), v) }
}

/// `Q8_0`: `w + 128`.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q8_0(rows: &[&[u8]], out: &mut [u8]) {
    q8_0_from::<128>(rows, out)
}

/// `Q8_0`: `w + ZERO`, for a `ZERO` of 0 or 128 (each byte's top bit flipped).
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q8_0_from<const ZERO: u8>(rows: &[&[u8]], out: &mut [u8]) {
    let top = _mm512_set1_epi8(ZERO as i8);
    each_block(rows, BLOCK_Q8_0_BYTES, Q8_BYTES, out, |blk, g| {
        // SAFETY: a block is a 2-byte scale and 32 codes.
        let (d, s) = unsafe { (f16s(blk, 0), steps(blk, 2)) };
        put(g, 0, _mm512_castps_si512(d));
        for (k, s) in s.into_iter().enumerate() {
            put(g, 64 + 64 * k, _mm512_xor_si512(s, top));
        }
    });
}

/// `Q1_0`: 129 where the weight's bit is set, 127 where clear.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q1_0(rows: &[&[u8]], out: &mut [u8]) {
    q1_0_from::<128>(rows, out)
}

/// `Q1_0`: `ZERO + 1` where the weight's bit is set, `ZERO − 1` where clear.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q1_0_from<const ZERO: u8>(rows: &[&[u8]], out: &mut [u8]) {
    let subs = QK1_0 / QK8_0;
    // Byte k / 8 of the lane in all four bytes, tested against bits k % 8 .. + 4.
    let bit = [_mm512_set1_epi32(0x0804_0201), _mm512_set1_epi32(0x8040_2010_u32 as i32)];
    let (set, clear) = (_mm512_set1_epi8(ZERO.wrapping_add(1) as i8), _mm512_set1_epi8(ZERO.wrapping_sub(1) as i8));
    each_block(rows, BLOCK_Q1_0_BYTES, subs * Q8_BYTES, out, |blk, g| {
        // SAFETY: a block is a 2-byte scale and 16 bytes of bits.
        let d = _mm512_castps_si512(unsafe { f16s(blk, 0) });
        for (s, g) in g.chunks_exact_mut(Q8_BYTES).enumerate() {
            put(g, 0, d);
            // SAFETY: as above, `s < 4`.
            let bits = unsafe { dwords(blk, 2 + 4 * s) };
            for i in 0..4 {
                let lane = _mm512_set_epi32(0x0C0C_0C0C, 0x0808_0808, 0x0404_0404, 0, 0x0C0C_0C0C, 0x0808_0808, 0x0404_0404, 0, 0x0C0C_0C0C, 0x0808_0808, 0x0404_0404, 0, 0x0C0C_0C0C, 0x0808_0808, 0x0404_0404, 0);
                let byte = _mm512_shuffle_epi8(bits, _mm512_add_epi8(lane, _mm512_set1_epi8(i as i8)));
                for (n, bit) in bit.iter().enumerate() {
                    put(g, 64 + 64 * (2 * i + n), _mm512_mask_blend_epi8(_mm512_test_epi8_mask(byte, *bit), clear, set));
                }
            }
        }
    });
}

/// `x` (i16 range, one per lane) in both i16 halves of its lane.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn twice(x: __m512i) -> __m512i {
    pair(x, x)
}

/// `lo` and `hi` (i16 range, one per lane) as each lane's i16 pair.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn pair(lo: __m512i, hi: __m512i) -> __m512i {
    _mm512_mask_blend_epi16(0xAAAA_AAAA, lo, _mm512_slli_epi32::<16>(hi))
}

/// Signed byte `i` of each lane.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn byte(v: __m512i, i: usize) -> __m512i {
    _mm512_srai_epi32::<24>(_mm512_sllv_epi32(v, _mm512_set1_epi32(24 - 8 * i as i32)))
}

/// `Q4_K` / `Q5_K` sub-block `j` of 32 weights: its scales and mins, one per lane.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn put_sub32(g: &mut [u8], j: usize, scale: __m512i, min: __m512i) {
    let a = twice(scale);
    put(g, k_a(WIDE_ROWS) + 128 * j, a);
    put(g, k_a(WIDE_ROWS) + 128 * j + 64, a);
    put(g, k_b(WIDE_ROWS) + 64 * j, twice(min));
}

/// `Q6_K` sub-blocks `2p` and `2p + 1` of 16 weights: their scales, one per lane, and the
/// offsets, `−32 ·` the scales.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn put_subs16(g: &mut [u8], p: usize, a0: __m512i, a1: __m512i) {
    put(g, k_a(WIDE_ROWS) + 128 * p, twice(a0));
    put(g, k_a(WIDE_ROWS) + 128 * p + 64, twice(a1));
    let offset = |a| _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_slli_epi32::<5>(a));
    put(g, k_b(WIDE_ROWS) + 64 * p, pair(offset(a0), offset(a1)));
}

/// `d` and `−dmin` of a `Q4_K` / `Q5_K` block.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn put_d_dmin(g: &mut [u8], d: __m512, dmin: __m512) {
    put(g, 0, _mm512_castps_si512(d));
    put(g, k_m(WIDE_ROWS), _mm512_xor_si512(_mm512_castps_si512(dmin), _mm512_set1_epi32(i32::MIN)));
}

/// `Q4_K` / `Q5_K` share `d`, `−dmin` and 8 (scale, min) pairs of 32 weights.
/// SAFETY (caller): each block is one of the two formats'.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn head_q45(blk: &Blocks, g: &mut [u8]) {
    // SAFETY: both f16 and the 12 scale bytes are inside the block's first 16.
    let (d, m, packed): (__m512, __m512, ScalesMins) =
        unsafe { (f16s(blk, 0), f16s(blk, 2), core::array::from_fn(|r| unpack_scale_min_k4(core::slice::from_raw_parts(blk[r].add(4), 12)))) };
    put_d_dmin(g, d, m);
    let sc: Blocks = core::array::from_fn(|r| packed[r].0.as_ptr());
    let mn: Blocks = core::array::from_fn(|r| packed[r].1.as_ptr());
    for j in 0..8 {
        // SAFETY: the 8 scales and 8 mins of each row.
        let (s, m) = unsafe { (dwords(&sc, j / 4 * 4), dwords(&mn, j / 4 * 4)) };
        put_sub32(g, j, byte(s, j % 4), byte(m, j % 4));
    }
}

/// `Q4_K`.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q4_k(rows: &[&[u8]], out: &mut [u8]) {
    let low = _mm512_set1_epi8(15);
    each_block(rows, BLOCK_Q4_K_BYTES, K_BYTES, out, |blk, g| {
        // SAFETY: the header, then 128 bytes of nibbles at 16.
        unsafe { head_q45(blk, g) };
        for n in 0..4 {
            // SAFETY: as above.
            let s = unsafe { steps(blk, 16 + 32 * n) };
            for (k, s) in s.into_iter().enumerate() {
                let at = k_q(WIDE_ROWS) + 64 * (16 * n + k);
                put(g, at, _mm512_and_si512(s, low));
                put(g, at + 64 * 8, _mm512_and_si512(_mm512_srli_epi16::<4>(s), low));
            }
        }
    });
}

/// Bits `at..at + BITS` of every byte (`BITS` ones in `mask`) moved to bit 4 up.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn high_bits(v: __m512i, at: usize, mask: __m512i) -> __m512i {
    _mm512_slli_epi16::<4>(_mm512_and_si512(_mm512_srlv_epi16(v, _mm512_set1_epi16(at as i16)), mask))
}

/// `Q5_K`: `Q4_K`'s nibbles with a fifth bit from 32 bytes at 16.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q5_k(rows: &[&[u8]], out: &mut [u8]) {
    let (low, one) = (_mm512_set1_epi8(15), _mm512_set1_epi8(1));
    each_block(rows, BLOCK_Q5_K_BYTES, K_BYTES, out, |blk, g| {
        // SAFETY: the header, 32 bytes of high bits at 16, 128 of nibbles at 48.
        let high = unsafe {
            head_q45(blk, g);
            steps(blk, 16)
        };
        for n in 0..4 {
            // SAFETY: as above.
            let s = unsafe { steps(blk, 48 + 32 * n) };
            for (k, s) in s.into_iter().enumerate() {
                let at = k_q(WIDE_ROWS) + 64 * (16 * n + k);
                put(g, at, _mm512_or_si512(_mm512_and_si512(s, low), high_bits(high[k], 2 * n, one)));
                put(g, at + 64 * 8, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(s), low), high_bits(high[k], 2 * n + 1, one)));
            }
        }
    });
}

/// `Q6_K`: 128 bytes of nibbles, 64 of high bit pairs, 16 signed scales, `d`; the offsets
/// are `−32 ·` the scales over `m = d`.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q6_k(rows: &[&[u8]], out: &mut [u8]) {
    let (low, three) = (_mm512_set1_epi8(15), _mm512_set1_epi8(3));
    each_block(rows, BLOCK_Q6_K_BYTES, K_BYTES, out, |blk, g| {
        // SAFETY (each read): inside the 210-byte block, at the offsets above.
        let d = _mm512_castps_si512(unsafe { f16s(blk, 208) });
        put(g, 0, d);
        put(g, k_m(WIDE_ROWS), d);
        for p in 0..8 {
            let v = unsafe { dwords(blk, 192 + p / 2 * 4) };
            put_subs16(g, p, byte(v, p % 2 * 2), byte(v, p % 2 * 2 + 1));
        }
        for n in 0..2 {
            let (lo, hi, high) = unsafe { (steps(blk, 64 * n), steps(blk, 64 * n + 32), steps(blk, 128 + 32 * n)) };
            for k in 0..8 {
                let at = |quarter: usize| k_q(WIDE_ROWS) + 64 * (32 * n + 8 * quarter + k);
                for (i, s) in [lo[k], hi[k]].into_iter().enumerate() {
                    put(g, at(i), _mm512_or_si512(_mm512_and_si512(s, low), high_bits(high[k], 2 * i, three)));
                    put(g, at(i + 2), _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(s), low), high_bits(high[k], 2 * i + 4, three)));
                }
            }
        }
    });
}

#[cfg(test)]
#[path = "repack512_tests.rs"]
mod tests;
