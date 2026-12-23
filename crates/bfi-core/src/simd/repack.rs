//! Run-time row interleaving for the `Q8_0`-activation weight types (ik_llama.cpp's
//! "run-time repacking" and its `q8_0_r8` layout).
//!
//! Ported from ik_llama.cpp (MIT); the full copyright and permission notices, with
//! the warranty disclaimer, are in `THIRD_PARTY_NOTICES` at the repository root.
//!
//! [`GROUP_ROWS`] weight rows are rewritten, per 32-weight sub-block, into one
//! [`GROUP_BLOCK_BYTES`] group block: the 8 rows' f32 scales, then for each 4-byte
//! group `k` (weights `4k..4k+4`) the 8 rows' bytes side by side. A group kernel then
//! loads 8 rows × 4 weights in one 32-byte vector and dots them against 4 broadcast
//! activation bytes, so each row's sum lands in its own lane and the scale/convert/FMA
//! work is shared by 8 rows. `Q1_0` rows expand to ±1 bytes with their block scale on
//! each of the block's four sub-blocks, so one group kernel serves both types.
//!
//! The matmul repacks a task's rows into task-local scratch once per prefill matmul
//! (the weights in memory keep their GGUF layout), so decode and every other reader of
//! the tensor see the original bytes.
//!
//! Only the native SIMD tables (x86_64, aarch64) have group kernels.
#![cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]

use bfi_gguf::{BLOCK_Q1_0_BYTES, BLOCK_Q8_0_BYTES, QK1_0, QK8_0};

/// Rows per group.
pub const GROUP_ROWS: usize = 8;
/// Weights per group sub-block (one `Q8_0` activation block).
pub const GROUP_ELEMS: usize = QK8_0;
/// Bytes per group sub-block: 8 f32 scales + 8 rows × 32 bytes.
pub const GROUP_BLOCK_BYTES: usize = GROUP_ROWS * 4 + GROUP_ROWS * GROUP_ELEMS;

/// Fewest prefill tokens for which repacking a `Q8_0` group beats the 1-row tiles: the
/// repack is a copy, paid once per task, and wins back its cost from 3 tokens. Measured
/// on AVX2 (Ryzen 7 7735HS, 4096², medians of 7 interleaved runs): 2 tokens 1446 µs
/// grouped vs 1324 tiled; 3: 1382 vs 1498; 4: 1488 vs 1719. Not measured on NEON.
pub const Q8_0_GROUP_MIN_TOKENS: usize = 3;
/// The same for `Q1_0`, whose repack also expands sign bits to bytes: 3 tokens 2175 µs
/// grouped vs 1708 tiled; 4: 2317 vs 2269; 5: 2655 vs 2785; 6: 2598 vs 2966; 8: 2387 vs
/// 3429.
pub const Q1_0_GROUP_MIN_TOKENS: usize = 5;

/// Rewrite exactly [`GROUP_ROWS`] equal-length rows into `out` (`n_in / 32` group
/// blocks of [`GROUP_BLOCK_BYTES`]).
pub type RepackFn = fn(rows: &[&[u8]], out: &mut [u8]);

/// Scatter row `r`'s 32 signed weight bytes `q` with scale `d` into group block `g`.
#[inline]
fn put(g: &mut [u8], r: usize, d: f32, q: &[u8]) {
    g[4 * r..4 * r + 4].copy_from_slice(&d.to_le_bytes());
    for k in 0..GROUP_ELEMS / 4 {
        let o = GROUP_ROWS * 4 + k * GROUP_ROWS * 4 + 4 * r;
        g[o..o + 4].copy_from_slice(&q[4 * k..4 * k + 4]);
    }
}

fn check(rows: &[&[u8]], block_bytes: usize, subs: usize, out: &[u8]) -> usize {
    assert_eq!(rows.len(), GROUP_ROWS, "a group is {GROUP_ROWS} rows");
    let nb = rows[0].len() / block_bytes;
    assert!(
        rows.iter().all(|r| r.len() == nb * block_bytes)
            && out.len() == nb * subs * GROUP_BLOCK_BYTES,
        "repack: rows of {} B into {} B",
        rows[0].len(),
        out.len()
    );
    nb
}

/// `Q8_0` rows (f16 scale, 32 × i8 per block).
pub fn repack_q8_0(rows: &[&[u8]], out: &mut [u8]) {
    check(rows, BLOCK_Q8_0_BYTES, 1, out);
    for (b, g) in out.chunks_exact_mut(GROUP_BLOCK_BYTES).enumerate() {
        for (r, row) in rows.iter().enumerate() {
            let blk = &row[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
            let d = bfi_gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            put(g, r, d, &blk[2..]);
        }
    }
}

/// `Q1_0` rows (f16 scale, 128 sign bits LSB first, per block) as ±1 bytes.
pub fn repack_q1_0(rows: &[&[u8]], out: &mut [u8]) {
    const SUBS: usize = QK1_0 / GROUP_ELEMS;
    let nb = check(rows, BLOCK_Q1_0_BYTES, SUBS, out);
    for (r, row) in rows.iter().enumerate() {
        for b in 0..nb {
            let blk = &row[b * BLOCK_Q1_0_BYTES..(b + 1) * BLOCK_Q1_0_BYTES];
            let d = bfi_gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for s in 0..SUBS {
                let mut q = [0u8; GROUP_ELEMS];
                for (j, v) in q.iter_mut().enumerate() {
                    let bit = (blk[2 + 4 * s + j / 8] >> (j % 8)) & 1;
                    *v = if bit != 0 { 1 } else { (-1i8) as u8 };
                }
                let g = (b * SUBS + s) * GROUP_BLOCK_BYTES;
                put(&mut out[g..g + GROUP_BLOCK_BYTES], r, d, &q);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_gguf::{dequant_tensor, lookup_type, synthetic_blocks, TYPE_Q1_0, TYPE_Q8_0};

    /// Row `r`'s weights back out of a repacked buffer: `d · q` per weight.
    fn unpack_row(packed: &[u8], r: usize) -> Vec<f32> {
        let mut w = Vec::new();
        for g in packed.chunks_exact(GROUP_BLOCK_BYTES) {
            let d = f32::from_le_bytes(g[4 * r..4 * r + 4].try_into().unwrap());
            for k in 0..GROUP_ELEMS / 4 {
                let o = GROUP_ROWS * 4 + k * GROUP_ROWS * 4 + 4 * r;
                w.extend(g[o..o + 4].iter().map(|&q| d * (q as i8) as f32));
            }
        }
        w
    }

    #[test]
    fn repacked_rows_hold_the_dequantized_weights() {
        for (id, repack) in [
            (TYPE_Q8_0, repack_q8_0 as RepackFn),
            (TYPE_Q1_0, repack_q1_0),
        ] {
            let ty = lookup_type(id).unwrap();
            let nb = 3;
            let w = synthetic_blocks(id, GROUP_ROWS * nb, 9).unwrap();
            let rows: Vec<&[u8]> = w.chunks_exact(nb * ty.block_bytes).collect();
            let mut out = vec![0u8; nb * ty.block_elems / GROUP_ELEMS * GROUP_BLOCK_BYTES];
            repack(&rows, &mut out);
            for (r, row) in rows.iter().enumerate() {
                let mut want = vec![0.0f32; nb * ty.block_elems];
                dequant_tensor(ty, row, &mut want).unwrap();
                assert_eq!(unpack_row(&out, r), want, "{} row {r}", ty.name);
            }
        }
    }

    #[test]
    #[should_panic(expected = "a group is 8 rows")]
    fn a_group_is_exactly_eight_rows() {
        let row = [0u8; BLOCK_Q8_0_BYTES];
        repack_q8_0(&[&row[..]; 7], &mut [0u8; GROUP_BLOCK_BYTES]);
    }
}
