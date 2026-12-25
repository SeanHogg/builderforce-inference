//! Shared K-quant scale/min nibble unpack (`get_scale_min_k4`, and all eight at once).
//!
//! Both follow ggml's `get_scale_min_k4` and the `kmask1..3` unpack of
//! `ggml_vec_dot_q4_K_q8_K` (`ggml-cpu/quants.c`). Ported from ggml (MIT, Copyright (c)
//! 2023-2026 The ggml authors); the full copyright and permission notice, with the
//! warranty disclaimer, is in `THIRD_PARTY_NOTICES` at the repository root.

/// The 6-bit `(scale, min)` of K-quant sub-block `j` (0..8) from a block's 12 packed
/// scale bytes.
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// All eight `(scales, mins)` of a block's 12 packed scale bytes at once — the word-wide
/// unpack of ggml's `ggml_vec_dot_q4_K_q8_K` (`kmask1..3`, see the module notice).
/// Equal to [`get_scale_min_k4`] for each `j`.
#[inline]
pub fn unpack_scale_min_k4(q: &[u8]) -> ([u8; 8], [u8; 8]) {
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    let w = |i: usize| u32::from_le_bytes([q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]]);
    let (u0, u1, u2) = (w(0), w(1), w(2));
    let sc_hi = (u2 & KMASK2) | (((u0 >> 6) & KMASK3) << 4);
    let m_hi = ((u2 >> 4) & KMASK2) | (((u1 >> 6) & KMASK3) << 4);
    let (sc_lo, m_lo) = (u0 & KMASK1, u1 & KMASK1);
    // One 64-bit value, so a vector load of the result is one register move, not a reload
    // of two smaller stores (which cannot be store-forwarded).
    let join = |lo: u32, hi: u32| (u64::from(lo) | (u64::from(hi) << 32)).to_le_bytes();
    (join(sc_lo, sc_hi), join(m_lo, m_hi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_all_equals_get_scale_min_k4_for_every_j() {
        let mut seed = 0x1234_5678u32;
        for _ in 0..500 {
            let mut q = [0u8; 12];
            for b in &mut q {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *b = (seed >> 24) as u8;
            }
            let (sc, m) = unpack_scale_min_k4(&q);
            for j in 0..8 {
                assert_eq!((sc[j], m[j]), get_scale_min_k4(j, &q), "j={j} q={q:?}");
            }
        }
    }
}
