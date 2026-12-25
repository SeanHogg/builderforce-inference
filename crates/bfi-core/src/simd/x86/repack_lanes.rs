//! The vector repacks into the step layouts of `simd::repack`, written once over the
//! vector width: `R` rows, one 32-bit lane each ([`super::repack512`]: a 16-row group,
//! [`super::repack256`]: one of its 8-row halves). They write the bytes of the scalar layout
//! functions (`repack_codes_as`, `repack::repack_k`), which stay the reference (step layouts
//! after ik_llama.cpp's `_r8` ones, see `THIRD_PARTY_NOTICES`).
//!
//! The order of work is what makes them cheap: 32 packed bytes of each of the `R` rows are
//! transposed as 4-byte units ([`RepackLanes::steps`], 8 vectors), and only then are nibbles
//! and high bits split, a whole vector of codes per instruction, so a 4-bit row is shuffled
//! once per two weights. A `Q4_K` block's low nibbles are weights `64g..64g + 32` and its
//! high ones the next 32, so every split vector is one step of the layout as it stands.

use crate::simd::repack::{k_a, k_b, k_bytes, k_m, k_q};
use bfi_gguf::{unpack_scale_min_k4, BLOCK_Q1_0_BYTES, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES, QK1_0, QK8_0};

/// Bytes of an `R`-row q8 group block: `R` f32 scales, then 8 steps of `4R` code bytes.
pub(super) const fn q8_bytes(rows: usize) -> usize {
    rows * 4 + rows * QK8_0
}

/// The rows' block `b`, each checked to lie inside its row.
pub(super) type Blocks<const R: usize> = [*const u8; R];

/// A vector of `R` 32-bit lanes. SAFETY (every function, caller): the vector's features are
/// enabled in the calling body, and pointers have the bytes read or written.
pub(super) trait RepackLanes<const R: usize>: Copy {
    /// `4R` bytes.
    unsafe fn load(p: *const u8) -> Self;
    unsafe fn store(self, p: *mut u8);
    /// `R` f16 at `p` as f32 bits.
    unsafe fn widen_f16(p: *const u8) -> Self;
    /// Every lane `v`.
    unsafe fn lanes(v: u32) -> Self;
    unsafe fn and(self, o: Self) -> Self;
    unsafe fn or(self, o: Self) -> Self;
    unsafe fn xor(self, o: Self) -> Self;
    /// Per lane: `self − o`, and the shifts by `n` (logical left, logical and arithmetic right).
    unsafe fn sub(self, o: Self) -> Self;
    unsafe fn shl(self, n: i32) -> Self;
    unsafe fn shr(self, n: i32) -> Self;
    unsafe fn sar(self, n: i32) -> Self;
    /// Byte `i` of each lane in all four of its bytes.
    unsafe fn splat_byte(self, i: usize) -> Self;
    /// Per byte: `set` where `self` has the (one) bit of `bit`, else `clear`.
    unsafe fn pick(self, bit: Self, set: Self, clear: Self) -> Self;
    /// Bytes `at..at + 32` of every block as 8 steps: lane `r` of step `k` is block `r`'s
    /// dword `k`.
    unsafe fn steps(blocks: &Blocks<R>, at: usize) -> [Self; 8];
}

/// Every byte `v`. SAFETY (caller, here and below): [`RepackLanes`]'s features.
#[inline(always)]
unsafe fn bytes<L: RepackLanes<R>, const R: usize>(v: u8) -> L {
    unsafe { L::lanes(u32::from_ne_bytes([v; 4])) }
}

/// `(blocks, group block)` for every block of `R` equal rows; `out` is `out_bytes` a block.
#[inline(always)]
fn blocks<'a, const R: usize>(rows: &'a [&'a [u8]], block_bytes: usize, out_bytes: usize, out: &'a mut [u8]) -> impl Iterator<Item = (Blocks<R>, &'a mut [u8])> {
    assert_eq!(rows.len(), R, "a wide group is {R} rows");
    let nb = rows[0].len() / block_bytes;
    assert!(rows.iter().all(|r| r.len() == nb * block_bytes) && out.len() == nb * out_bytes, "repack: rows of {} B into {} B", rows[0].len(), out.len());
    out.chunks_exact_mut(out_bytes).enumerate().map(move |(b, g)| (core::array::from_fn(|r| rows[r][b * block_bytes..][..block_bytes].as_ptr()), g))
}

/// Little-endian dword at byte `at` of every block, one per lane.
/// SAFETY (caller): 4 readable bytes there in each.
#[inline(always)]
unsafe fn dwords<L: RepackLanes<R>, const R: usize>(blocks: &Blocks<R>, at: usize) -> L {
    // SAFETY: the caller's; `v` is `4R` bytes.
    unsafe {
        let v: [u32; R] = core::array::from_fn(|r| blocks[r].add(at).cast::<u32>().read_unaligned());
        L::load(v.as_ptr().cast())
    }
}

/// The f16 at byte `at` of every block, widened. SAFETY (caller): 2 readable bytes there.
#[inline(always)]
unsafe fn f16s<L: RepackLanes<R>, const R: usize>(blocks: &Blocks<R>, at: usize) -> L {
    // SAFETY: the caller's; `v` is `2R` bytes.
    unsafe {
        let v: [u16; R] = core::array::from_fn(|r| blocks[r].add(at).cast::<u16>().read_unaligned());
        L::widen_f16(v.as_ptr().cast())
    }
}

/// Store `v` at byte `at` of `g`.
#[inline(always)]
unsafe fn put<L: RepackLanes<R>, const R: usize>(g: &mut [u8], at: usize, v: L) {
    // SAFETY: the `4R` bytes are checked by the slice.
    unsafe { v.store(g[at..at + 4 * R].as_mut_ptr()) }
}

/// `Q8_0`, each code `w` stored as `w ^ flip` (0: as it is, 128: the unsigned `w + 128`).
#[inline(always)]
pub(super) unsafe fn q8_0<L: RepackLanes<R>, const R: usize>(rows: &[&[u8]], flip: u8, out: &mut [u8]) {
    // SAFETY: a block is a 2-byte scale and 32 codes.
    unsafe {
        let flip: L = bytes(flip);
        for (blk, g) in blocks::<R>(rows, BLOCK_Q8_0_BYTES, q8_bytes(R), out) {
            put(g, 0, f16s::<L, R>(&blk, 0));
            for (k, s) in L::steps(&blk, 2).into_iter().enumerate() {
                put(g, 4 * R * (1 + k), s.xor(flip));
            }
        }
    }
}

/// `Q1_0`, each ±1 weight `w` stored as the unsigned `w + zero`.
#[inline(always)]
pub(super) unsafe fn q1_0<L: RepackLanes<R>, const R: usize>(rows: &[&[u8]], zero: u8, out: &mut [u8]) {
    // SAFETY: a block is a 2-byte scale and 16 bytes of bits.
    unsafe {
        // Byte k / 8 of the lane in all four bytes, tested against bits k % 8 .. + 4.
        let bit = [L::lanes(0x0804_0201), L::lanes(0x8040_2010)];
        let (set, clear): (L, L) = (bytes(zero + 1), bytes(zero - 1));
        for (blk, g) in blocks::<R>(rows, BLOCK_Q1_0_BYTES, QK1_0 / QK8_0 * q8_bytes(R), out) {
            let d: L = f16s(&blk, 0);
            for (s, g) in g.chunks_exact_mut(q8_bytes(R)).enumerate() {
                put(g, 0, d);
                let bits: L = dwords(&blk, 2 + 4 * s);
                for i in 0..4 {
                    let byte = bits.splat_byte(i);
                    for (n, &bit) in bit.iter().enumerate() {
                        put(g, 4 * R * (1 + 2 * i + n), byte.pick(bit, set, clear));
                    }
                }
            }
        }
    }
}

/// `lo` and `hi` (i16 range, one per lane) as each lane's i16 pair.
#[inline(always)]
unsafe fn pair<L: RepackLanes<R>, const R: usize>(lo: L, hi: L) -> L {
    unsafe { lo.and(L::lanes(0xFFFF)).or(hi.shl(16)) }
}

/// Signed byte `i` of each lane.
#[inline(always)]
unsafe fn byte<L: RepackLanes<R>, const R: usize>(v: L, i: usize) -> L {
    unsafe { v.shl(24 - 8 * i as i32).sar(24) }
}

/// `Q4_K` / `Q5_K` share `d`, `−dmin` and 8 (scale, min) pairs of 32 weights.
/// SAFETY (caller): each block is one of the two formats'.
#[inline(always)]
unsafe fn head_q45<L: RepackLanes<R>, const R: usize>(blk: &Blocks<R>, g: &mut [u8]) {
    // SAFETY: both f16 and the 12 scale bytes are inside the block's first 16; `sc` and `mn`
    // point at 8 bytes a row.
    unsafe {
        put(g, 0, f16s::<L, R>(blk, 0));
        put(g, k_m(R), f16s::<L, R>(blk, 2).xor(L::lanes(1 << 31)));
        let packed: [([u8; 8], [u8; 8]); R] = core::array::from_fn(|r| unpack_scale_min_k4(core::slice::from_raw_parts(blk[r].add(4), 12)));
        let sc: Blocks<R> = core::array::from_fn(|r| packed[r].0.as_ptr());
        let mn: Blocks<R> = core::array::from_fn(|r| packed[r].1.as_ptr());
        for j in 0..8 {
            let s: L = byte(dwords(&sc, j / 4 * 4), j % 4);
            let m: L = byte(dwords(&mn, j / 4 * 4), j % 4);
            put(g, k_a(R) + 8 * R * j, pair(s, s));
            put(g, k_a(R) + 8 * R * j + 4 * R, pair(s, s));
            put(g, k_b(R) + 4 * R * j, pair(m, m));
        }
    }
}

/// `Q4_K`.
#[inline(always)]
pub(super) unsafe fn q4_k<L: RepackLanes<R>, const R: usize>(rows: &[&[u8]], out: &mut [u8]) {
    // SAFETY: the header, then 128 bytes of nibbles at 16.
    unsafe {
        let low: L = bytes(15);
        for (blk, g) in blocks::<R>(rows, BLOCK_Q4_K_BYTES, k_bytes(R), out) {
            head_q45::<L, R>(&blk, g);
            for n in 0..4 {
                for (k, s) in L::steps(&blk, 16 + 32 * n).into_iter().enumerate() {
                    let at = k_q(R) + 4 * R * (16 * n + k);
                    put(g, at, s.and(low));
                    put(g, at + 4 * R * 8, s.shr(4).and(low));
                }
            }
        }
    }
}

/// The bits of every byte that `mask` keeps after a shift down by `at`, moved to bit 4 up.
/// The mask drops what the 32-bit shift brings in from the byte above.
#[inline(always)]
unsafe fn high_bits<L: RepackLanes<R>, const R: usize>(v: L, at: usize, mask: L) -> L {
    unsafe { v.shr(at as i32).and(mask).shl(4) }
}

/// `Q5_K`: `Q4_K`'s nibbles with a fifth bit from 32 bytes at 16.
#[inline(always)]
pub(super) unsafe fn q5_k<L: RepackLanes<R>, const R: usize>(rows: &[&[u8]], out: &mut [u8]) {
    // SAFETY: the header, 32 bytes of high bits at 16, 128 of nibbles at 48.
    unsafe {
        let (low, one): (L, L) = (bytes(15), bytes(1));
        for (blk, g) in blocks::<R>(rows, BLOCK_Q5_K_BYTES, k_bytes(R), out) {
            head_q45::<L, R>(&blk, g);
            let high = L::steps(&blk, 16);
            for n in 0..4 {
                for (k, s) in L::steps(&blk, 48 + 32 * n).into_iter().enumerate() {
                    let at = k_q(R) + 4 * R * (16 * n + k);
                    put(g, at, s.and(low).or(high_bits(high[k], 2 * n, one)));
                    put(g, at + 4 * R * 8, s.shr(4).and(low).or(high_bits(high[k], 2 * n + 1, one)));
                }
            }
        }
    }
}

/// `Q6_K`: 128 bytes of nibbles, 64 of high bit pairs, 16 signed scales, `d`; the offsets
/// are `−32 ·` the scales over `m = d`.
#[inline(always)]
pub(super) unsafe fn q6_k<L: RepackLanes<R>, const R: usize>(rows: &[&[u8]], out: &mut [u8]) {
    // SAFETY: every read is inside the 210-byte block, at the offsets above.
    unsafe {
        let (low, three, zero): (L, L, L) = (bytes(15), bytes(3), bytes(0));
        for (blk, g) in blocks::<R>(rows, BLOCK_Q6_K_BYTES, k_bytes(R), out) {
            let d: L = f16s(&blk, 208);
            put(g, 0, d);
            put(g, k_m(R), d);
            for p in 0..8 {
                let v: L = dwords(&blk, 192 + p / 2 * 4);
                let (a0, a1) = (byte(v, p % 2 * 2), byte(v, p % 2 * 2 + 1));
                put(g, k_a(R) + 8 * R * p, pair(a0, a0));
                put(g, k_a(R) + 8 * R * p + 4 * R, pair(a1, a1));
                put(g, k_b(R) + 4 * R * p, pair(zero.sub(a0.shl(5)), zero.sub(a1.shl(5))));
            }
            for n in 0..2 {
                let nibbles = [L::steps(&blk, 64 * n), L::steps(&blk, 64 * n + 32)];
                let high = L::steps(&blk, 128 + 32 * n);
                for (i, s) in nibbles.iter().enumerate() {
                    for k in 0..8 {
                        let at = k_q(R) + 4 * R * (32 * n + 8 * i + k);
                        put(g, at, s[k].and(low).or(high_bits(high[k], 2 * i, three)));
                        put(g, at + 4 * R * 16, s[k].shr(4).and(low).or(high_bits(high[k], 2 * i + 4, three)));
                    }
                }
            }
        }
    }
}

/// The five formats' entry points on vector `$lanes` of `$r` rows, compiled with `$features`.
macro_rules! repack_entries {
    ($lanes:ty, $r:literal, $features:literal) => {
        repack_entries!(@one $lanes, $r, $features, q8_0, flip);
        repack_entries!(@one $lanes, $r, $features, q1_0, zero);
        repack_entries!(@one $lanes, $r, $features, q4_k);
        repack_entries!(@one $lanes, $r, $features, q5_k);
        repack_entries!(@one $lanes, $r, $features, q6_k);
    };
    (@one $lanes:ty, $r:literal, $features:literal, $name:ident $(, $arg:ident)?) => {
        #[target_feature(enable = $features)]
        pub(super) fn $name(rows: &[&[u8]], $($arg: u8,)? out: &mut [u8]) {
            // SAFETY: the vector's features are this function's.
            unsafe { super::repack_lanes::$name::<$lanes, $r>(rows, $($arg,)? out) }
        }
    };
}
pub(super) use repack_entries;

#[cfg(test)]
#[path = "repack_lanes_tests.rs"]
mod tests;
