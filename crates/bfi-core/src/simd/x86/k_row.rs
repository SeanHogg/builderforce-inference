//! The one-token `Q4_K` / `Q5_K` / `Q6_K` row on AVX-512 VNNI (zmm): 64 weights a step.
//!
//! The AVX2 tile (`super::kquant`) spends a `maddubs` + `madd` pair and a scale broadcast
//! per 32 weights. Here one `vpdpbusd` takes 64 weights (u8 weight × s8 activation) into
//! 16 lanes of four products each, two such vectors pack into i16 lanes, and one
//! `vpdpwssd` multiplies them by their sub-block scales and accumulates.
//!
//! Bits: every step is exact. A lane holds four products, `|·| ≤ 4 · 63 · 128 = 32256`,
//! so `packs` never saturates; `vpdpwssd` adds two i16 × i16 products in i32. So `S` and
//! `M` are the AVX2 tile's integers for every input, and the fold is the tile's own
//! (`tile::k_fold`, `tile::k_fold_merged`): the same bits.

use core::arch::x86_64::*;

use bfi_gguf::{unpack_scale_min_k4, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES};

use super::kquant::{bsums, q45_mins, q6_scales16};
use super::{f16_at, load32};
use crate::simd::act::BlockQ8K;
use crate::simd::ahead::fetch_row;
use crate::simd::decode_rows::DecodeActs;
use crate::simd::decode_step::StepKernel;
use crate::simd::tile::{k_fold, k_fold_merged, k_round, kernel_blocks};

/// A K-quant's row kernel, as [`entry`] registers it.
pub(super) trait KRow {
    /// One row · the activations. SAFETY (caller): `vnni::avx512_vnni()` held.
    unsafe fn row(row: &[u8], xs: &[BlockQ8K], out: &mut [f32]);
}

macro_rules! k_rows {
    ($($name:ident: $row:ident),*) => {$(
        pub(super) struct $name;
        impl KRow for $name {
            unsafe fn row(row: &[u8], xs: &[BlockQ8K], out: &mut [f32]) {
                // SAFETY: the caller's.
                unsafe { $row(row, xs, out) }
            }
        }
    )*};
}
k_rows!(Q4: q4_k_row, Q5: q5_k_row, Q6: q6_k_row);

/// `K`'s `decode_streams` kernel without hints.
///
/// # Safety
///
/// It does not check the CPU: install it only in a table that is selected after
/// `vnni::avx512_vnni()` held.
pub(super) const unsafe fn entry<K: KRow>() -> StepKernel {
    StepKernel::Rows { rows: rows::<K>, sums: false }
}

/// [`entry`], hinting the rows ahead.
///
/// # Safety
///
/// As [`entry`].
pub(super) const unsafe fn entry_ahead<K: KRow>() -> StepKernel {
    StepKernel::RowsAhead { rows: rows_ahead::<K>, sums: false }
}

fn rows<K: KRow>(w: &[u8], acts: &DecodeActs<'_>, out: &mut [f32]) {
    each_row::<K>(w, acts, out, |_| {})
}

fn rows_ahead<K: KRow>(w: &[u8], acts: &DecodeActs<'_>, end: *const u8, out: &mut [f32]) {
    each_row::<K>(w, acts, out, |row| fetch_row(row.as_ptr(), row.len(), end))
}

/// `out[r]` = row `r` of `w` · the activations; `before` sees each row first.
#[inline(always)]
fn each_row<K: KRow>(w: &[u8], acts: &DecodeActs<'_>, out: &mut [f32], before: impl Fn(&[u8])) {
    if out.is_empty() {
        return;
    }
    let rb = w.len() / out.len();
    assert!(rb > 0 && w.len() == out.len() * rb, "k rows shape: {} B for {} rows", w.len(), out.len());
    for (row, y) in w.chunks_exact(rb).zip(out.chunks_exact_mut(1)) {
        before(row);
        // SAFETY: only a table installed after detection holds these ([`entry`]).
        unsafe { K::row(row, acts.q8k, y) }
    }
}

/// `[S, M]`: the sums of `s`'s 16 and of `m`'s 8 i32 lanes, in one shuffle tree.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn sums(s: __m512i, m: __m256i) -> (i32, i32) {
    let s = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64::<1>(s));
    let t = _mm256_hadd_epi32(s, m);
    let t = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t));
    let v = _mm_cvtsi128_si64(_mm_hadd_epi32(t, t));
    (v as i32, (v >> 32) as i32)
}

/// 64 activation bytes from weight `64·k`. SAFETY (caller): `k < 4`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn act64(y: &BlockQ8K, k: usize) -> __m512i {
    // SAFETY: `64k + 64 <= 256`.
    unsafe { _mm512_loadu_si512(y.qs.as_ptr().add(64 * k).cast()) }
}

/// The low nibbles of `v`'s bytes with the bits of `high` that `keep` holds above them.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn with_high(v: __m512i, high: __m512i, keep: i8) -> __m512i {
    // 0xCA: the first operand selects the second (1) or the third (0).
    let joined = _mm512_ternarylogic_epi64::<0xCA>(_mm512_set1_epi8(0x0F), v, high);
    _mm512_and_si512(joined, _mm512_set1_epi8(keep))
}

/// `acc + Σ scale · Σ_4 u·y` over the 128 weights `u` (64 each) and activations from
/// weight `128·n`; `scales` holds each packed lane's sub-block scale (i16).
/// SAFETY (caller): `n < 2`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn add_128(acc: __m512i, u: [__m512i; 2], y: &BlockQ8K, n: usize, scales: __m512i) -> __m512i {
    let zero = _mm512_setzero_si512();
    // SAFETY: `2n + 1 < 4`.
    let (y0, y1) = unsafe { (act64(y, 2 * n), act64(y, 2 * n + 1)) };
    let pairs = _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u[0], y0), _mm512_dpbusd_epi32(zero, u[1], y1));
    _mm512_dpwssd_epi32(acc, pairs, scales)
}

/// `packs(a, b)` puts `a`'s 128-bit lane `l` in words `8l..+4` and `b`'s in `8l + 4..+4`:
/// the index of each word's scale, for `per_vector` sub-blocks per 64-weight vector and
/// vectors `2n`, `2n + 1`.
const fn scale_words(per_vector: usize, n: usize) -> [i16; 32] {
    let mut idx = [0i16; 32];
    let mut w = 0;
    while w < 32 {
        let (lane, second) = (w / 8, (w % 8) / 4);
        idx[w] = ((2 * n + second) * per_vector + lane * per_vector / 4) as i16;
        w += 1;
    }
    idx
}

/// `words[idx[w]]` in word `w`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn spread(words: __m256i, idx: &'static [i16; 32]) -> __m512i {
    // SAFETY: `idx` is 64 bytes.
    let idx = unsafe { _mm512_loadu_si512(idx.as_ptr().cast()) };
    _mm512_permutexvar_epi16(idx, _mm512_castsi256_si512(words))
}

/// `Q4_K` / `Q5_K` (`HIGH`: the fifth bits from the block's 32 `qh` bytes at 16).
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn q45_row<const HIGH: bool>(row: &[u8], xs: &[BlockQ8K], block_bytes: usize, out: &mut [f32]) {
    static WORDS: [[i16; 32]; 2] = [scale_words(2, 0), scale_words(2, 1)];
    let nb = kernel_blocks("tile", row, block_bytes, 1, xs, xs.len(), 1);
    let qs_off = if HIGH { 48 } else { 16 };
    let mut acc = 0.0f64;
    for (blk, y) in row.chunks_exact(block_bytes).zip(&xs[..nb]) {
        let (d, m) = (f16_at(blk, 0), -f16_at(blk, 2));
        let (sc, mn) = unpack_scale_min_k4(&blk[4..16]);
        let sc = _mm256_castsi128_si256(_mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(sc))));
        // SAFETY: HIGH's block has its `qh` at bytes 16..48.
        let qh = if HIGH { unsafe { load32(blk.as_ptr().add(16)) } } else { _mm256_setzero_si256() };
        let qh = _mm512_broadcast_i64x4(qh);
        // Weights 64g..+64: the low nibbles of 32 bytes, then their high nibbles. A fifth
        // bit is bit 2g (low half) or 2g + 1 (high half) of its byte, rotated to bit 4.
        let values = |g: usize| {
            // SAFETY: the block's 128 value bytes start at `qs_off`; `g < 4`.
            let bits = _mm512_broadcast_i64x4(unsafe { load32(blk.as_ptr().add(qs_off + 32 * g)) });
            let v = _mm512_srlv_epi64(bits, _mm512_setr_epi64(0, 0, 0, 0, 4, 4, 4, 4));
            if HIGH {
                let (l, h) = (4 - 2 * g as i64, 3 - 2 * g as i64);
                with_high(v, _mm512_rolv_epi64(qh, _mm512_setr_epi64(l, l, l, l, h, h, h, h)), 0x1F)
            } else {
                _mm512_and_si512(v, _mm512_set1_epi8(0x0F))
            }
        };
        // SAFETY: `n < 2`.
        let s = unsafe { add_128(_mm512_setzero_si512(), [values(0), values(1)], y, 0, spread(sc, &WORDS[0])) };
        let s = unsafe { add_128(s, [values(2), values(3)], y, 1, spread(sc, &WORDS[1])) };
        let (s, mm) = sums(s, _mm256_madd_epi16(q45_mins(mn), bsums(y)));
        acc = k_fold(acc, d, m, y.d, s, mm);
    }
    k_round(&[acc], out);
}

/// One `Q4_K` row · one token.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn q4_k_row(row: &[u8], xs: &[BlockQ8K], out: &mut [f32]) {
    q45_row::<false>(row, xs, BLOCK_Q4_K_BYTES, out)
}

/// One `Q5_K` row · one token.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn q5_k_row(row: &[u8], xs: &[BlockQ8K], out: &mut [f32]) {
    q45_row::<true>(row, xs, BLOCK_Q5_K_BYTES, out)
}

/// One `Q6_K` row · one token.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn q6_k_row(row: &[u8], xs: &[BlockQ8K], out: &mut [f32]) {
    static WORDS: [[i16; 32]; 2] = [scale_words(4, 0), scale_words(4, 1)];
    let nb = kernel_blocks("tile", row, BLOCK_Q6_K_BYTES, 1, xs, xs.len(), 1);
    let mut acc = 0.0f64;
    for (blk, y) in row.chunks_exact(BLOCK_Q6_K_BYTES).zip(&xs[..nb]) {
        let d = f16_at(blk, 208);
        // SAFETY: the whole 210-byte block is in `blk`.
        let sc16 = unsafe { q6_scales16(blk.as_ptr()) };
        // Weights 128n..+128: the low nibbles of 64 bytes, then their high nibbles; the
        // bits 4 and 5 are 2-bit field `f` of a `qh` byte, rotated up from bit 2f.
        let values = |n: usize| {
            // SAFETY: ql is bytes 0..128, qh 128..192; `n < 2`.
            let (l, h) = unsafe {
                (_mm512_loadu_si512(blk.as_ptr().add(64 * n).cast()), load32(blk.as_ptr().add(128 + 32 * n)))
            };
            let h = _mm512_broadcast_i64x4(h);
            [
                with_high(l, _mm512_rolv_epi64(h, _mm512_setr_epi64(4, 4, 4, 4, 2, 2, 2, 2)), 0x3F),
                with_high(
                    _mm512_srli_epi64::<4>(l),
                    _mm512_rolv_epi64(h, _mm512_setr_epi64(0, 0, 0, 0, 62, 62, 62, 62)),
                    0x3F,
                ),
            ]
        };
        // SAFETY: `n < 2`.
        let s = unsafe { add_128(_mm512_setzero_si512(), values(0), y, 0, spread(sc16, &WORDS[0])) };
        let s = unsafe { add_128(s, values(1), y, 1, spread(sc16, &WORDS[1])) };
        // w = d·sc·(q − 32): Σ sc·(q − 32)·y = S − 32 · Σ sc · bsum, exact.
        let (s, mm) = sums(s, _mm256_madd_epi16(sc16, bsums(y)));
        acc = k_fold_merged(acc, d, y.d, s - 32 * mm);
    }
    k_round(&[acc], out);
}

#[cfg(test)]
mod tests {
    use super::super::vnni::avx512_vnni;
    use super::*;
    use crate::simd::act::{quantize_rows, ActBlock};
    use crate::skip_test;
    use bfi_gguf::{synthetic_blocks, synthetic_floats, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K};

    #[test]
    fn each_packed_word_takes_the_scale_of_its_own_sub_block() {
        // Q4_K: 2 scales per 64 weights, 128-bit lanes 0-1 and 2-3; Q6_K: one per lane.
        for (per_vector, n) in [(2, 0), (2, 1), (4, 0), (4, 1)] {
            for (w, &i) in scale_words(per_vector, n).iter().enumerate() {
                let weight = 64 * (2 * n + (w % 8) / 4) + 16 * (w / 8);
                assert_eq!(i as usize, weight / (64 / per_vector), "word {w}");
            }
        }
    }

    #[test]
    #[ignore = "bench"]
    fn time_group_kernels_by_size() {
        use super::super::layout512::layouts;
        use crate::simd::layout::{LayoutDot, LAYOUT_ROWS};
        type Row = unsafe fn(&[u8], &[BlockQ8K], &mut [f32]);
        let rows: [(u32, Row); 2] = [(TYPE_Q4_K, q4_k_row), (TYPE_Q6_K, q6_k_row)];
        for k in layouts() {
            let l = k.layout;
            let Some(&(id, zmm)) = rows.iter().find(|r| r.0 == l.type_id) else { continue };
            let (LayoutDot::Q8K(dot), LayoutDot::Q8K(ahead)) = (k.dot, k.dot_ahead) else { unreachable!() };
            let nb = 10;
            let (rb, gb) = (nb * l.block_bytes, LAYOUT_ROWS * nb * l.block_bytes);
            let xs: Vec<BlockQ8K> = quantize_rows(&synthetic_floats(nb * BlockQ8K::ELEMS, 3), 1, nb * BlockQ8K::ELEMS);
            let big = synthetic_blocks(id, (384 << 20) / gb * LAYOUT_ROWS * nb, 5).unwrap();
            let mut groups = vec![1u8; big.len()];
            for (name, write) in [("scalar", l.write), ("this CPU's", k.write)] {
                let mut t: Vec<f64> = (0..5)
                    .map(|_| {
                        let t0 = std::time::Instant::now();
                        for (g, o) in big.chunks_exact(gb).zip(groups.chunks_exact_mut(gb)) {
                            l.write_group(write, &core::array::from_fn(|r| &g[r * rb..(r + 1) * rb]), o);
                        }
                        big.len() as f64 / t0.elapsed().as_nanos() as f64
                    })
                    .collect();
                t.sort_by(f64::total_cmp);
                println!("WRITE | {id} | {name} | {:.2} ({:.2}-{:.2}) GB/s", t[2], t[0], t[4]);
            }
            for threads in [1usize, 2] {
                for size in [128usize << 10, 4 << 20, 384 << 20] {
                    let part = size.min(big.len() / threads) / gb * gb;
                    let reps = ((1usize << 30) / part).max(2);
                    let mut t = [const { Vec::new() }; 7];
                    for _ in 0..5 {
                        for (v, t) in t.iter_mut().enumerate() {
                            let t0 = std::time::Instant::now();
                            std::thread::scope(|s| {
                                for n in 0..threads {
                                    let (w, g, xs) = (&big[n * part..(n + 1) * part], &groups[n * part..(n + 1) * part], &xs);
                                    s.spawn(move || {
                                        let mut sum = 0.0f32;
                                        for _ in 0..reps {
                                            // 4 and 5: the groups in 2 and 4 streams; 6: the rows in 4.
                                            if v >= 4 {
                                                let (ways, unit) = [(2, gb), (4, gb), (4, rb)][v - 4];
                                                let src = if v == 6 { w } else { g };
                                                let one = src.len() / unit / ways * unit;
                                                for at in (0..one).step_by(unit) {
                                                    for way in 0..ways {
                                                        let s = &src[way * one + at..way * one + at + unit];
                                                        let mut y = [0.0f32; LAYOUT_ROWS];
                                                        // SAFETY: `layouts` is empty without the features.
                                                        if v == 6 { unsafe { zmm(s, xs, &mut y[..1]) } } else { dot(s, xs, &mut y) }
                                                        sum += y[0];
                                                    }
                                                }
                                            } else if v < 2 {
                                                for row in w.chunks_exact(rb) {
                                                    if v == 1 {
                                                        fetch_row(row.as_ptr(), rb, w.as_ptr_range().end);
                                                    }
                                                    let mut y = [0.0f32];
                                                    // SAFETY: `layouts` is empty without the features.
                                                    unsafe { zmm(row, xs, &mut y) };
                                                    sum += y[0];
                                                }
                                            } else {
                                                for g in g.chunks_exact(gb) {
                                                    let mut y = [0.0f32; LAYOUT_ROWS];
                                                    if v == 2 { dot(g, xs, &mut y) } else { ahead(g, xs, &mut y) }
                                                    sum += y[0];
                                                }
                                            }
                                        }
                                        std::hint::black_box(sum);
                                    });
                                }
                            });
                            t.push((threads * reps * part) as f64 / t0.elapsed().as_nanos() as f64);
                        }
                    }
                    let m: Vec<String> = t.iter_mut().map(|t| { t.sort_by(f64::total_cmp); format!("{:.1} ({:.1}-{:.1})", t[2], t[0], t[4]) }).collect();
                    println!("SIZE | {id} | {threads} threads | {} KB each | row {} | row+pf {} | groups {} | groups+pf {} | groups2 {} | groups4 {} | rows4 {} GB/s", part >> 10, m[0], m[1], m[2], m[3], m[4], m[5], m[6]);
                }
            }
        }
    }

    #[test]
    fn regression_the_zmm_k_rows_equal_the_avx2_tiles_bit_for_bit() {
        if !avx512_vnni() {
            skip_test("AVX-512 VNNI/BW/VL not detected; zmm K-row test skipped");
            return;
        }
        type Row = unsafe fn(&[u8], &[BlockQ8K], &mut [f32]);
        type Tile = fn(&[u8], &[BlockQ8K], usize, &mut [f32]);
        let kernels: [(u32, usize, Row, Tile); 3] = [
            (TYPE_Q4_K, BLOCK_Q4_K_BYTES, q4_k_row, super::super::tile_q4_k),
            (TYPE_Q5_K, BLOCK_Q5_K_BYTES, q5_k_row, super::super::tile_q5_k),
            (TYPE_Q6_K, BLOCK_Q6_K_BYTES, q6_k_row, super::super::tile_q6_k),
        ];
        for (id, bytes, zmm, avx2) in kernels {
            // Every code, scale and min at its largest (`Q6_K` scales −128), f16 scales 1.0.
            let mut full = vec![0xFF; bytes];
            for at in if id == TYPE_Q6_K { vec![208] } else { vec![0, 2] } {
                full[at..at + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
            }
            if id == TYPE_Q6_K {
                full[192..208].fill(0x80);
            }
            let mut cases = vec![(3, full.repeat(3))];
            cases.extend([1, 2, 4, 12].map(|nb| (nb, synthetic_blocks(id, 5 * nb, 31 + nb as u32).unwrap())));
            for (nb, w) in &cases {
                let (nb, n) = (*nb, nb * BlockQ8K::ELEMS);
                for x in [synthetic_floats(n, 3 + nb as u32), vec![1.0; n], vec![-1.0; n]] {
                    let xs: Vec<BlockQ8K> = quantize_rows(&x, 1, n);
                    for (r, row) in w.chunks_exact(nb * bytes).enumerate() {
                        let (mut got, mut want) = ([f32::NAN], [0.0f32]);
                        // SAFETY: the features were just detected.
                        unsafe { zmm(row, &xs, &mut got) };
                        avx2(row, &xs, nb, &mut want);
                        assert_eq!(got[0].to_bits(), want[0].to_bits(), "type {id}, {nb} blocks, row {r}");
                    }
                }
            }
        }
    }
}
