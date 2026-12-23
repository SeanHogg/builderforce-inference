//! Row interleaving for the prefill group kernels (ik_llama.cpp's "run-time
//! repacking", its `q8_0_r8` layout, and the `q8_k_r8` idea of converting K-quants to
//! interleaved 8-bit rows for large batches).
//!
//! Ported from ik_llama.cpp (MIT); the full copyright and permission notices, with
//! the warranty disclaimer, are in `THIRD_PARTY_NOTICES` at the repository root.
//!
//! [`GROUP_ROWS`] weight rows are rewritten into one group: per step of 4 weights, the 8
//! rows' 4 bytes side by side (32 bytes), so a kernel loads 8 rows × 4 weights in one
//! vector and dots them against 4 broadcast activation bytes — each row's sum lands in
//! its own lane and the scale/convert/FMA work is shared by the 8 rows. Two layouts:
//!
//! - **q8** ([`GROUP_BLOCK_BYTES`] per 32 weights, `Q8_0` activations): the 8 rows' f32
//!   scales, then 8 steps of 32 bytes of signed codes. `Q8_0`, `Q1_0` (±1), `PQ2_0`
//!   (−1..2) and `PTQ1_0` (−1..1) all repack into it from their codes
//!   (`bfi_gguf::CodesFn`), so one group kernel serves the four.
//! - **k** ([`K_GROUP_BYTES`] per 256 weights, `Q8_K` activations): `d[8]`, `m[8]`
//!   (f32), the 16 sub-block scales `a` (i16, each row's twice: lanes `2r`, `2r+1`), the
//!   8 sub-block pairs' offsets `b` (i16, lane `2r` = sub-block `2p`, `2r+1` = `2p+1`),
//!   then 64 steps of 32 bytes of unsigned values (`bfi_gguf::KBlock`). `Q4_K`, `Q5_K`
//!   and `Q6_K` share it.
//!
//! The matmul repacks a task's rows into task-local scratch once per prefill matmul
//! (the weights in memory keep their GGUF layout), so decode and every other reader of
//! the tensor see the original bytes. Only the native SIMD tables (x86_64, aarch64)
//! have group kernels.
#![cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]

use bfi_gguf::{
    pq2_0_codes, ptq1_0_codes, q1_0_codes, q8_0_codes, unpack_q4_k, unpack_q5_k, unpack_q6_k,
    CodesFn, KUnpackFn, BLOCK_PQ2_0_BYTES, BLOCK_PTQ1_0_BYTES, BLOCK_Q1_0_BYTES,
    BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES, QK1_0, QK8_0, QK_K,
    QK_PQ2_0, QK_PTQ1_0,
};

/// Rows per group.
pub const GROUP_ROWS: usize = 8;
/// Weights per q8 group sub-block (one `Q8_0` activation block).
pub const GROUP_ELEMS: usize = QK8_0;
/// Bytes per q8 group sub-block: 8 f32 scales + 8 rows × 32 bytes.
pub const GROUP_BLOCK_BYTES: usize = GROUP_ROWS * 4 + GROUP_ROWS * GROUP_ELEMS;

/// k layout offsets inside one [`K_GROUP_BYTES`] group block.
pub const K_D: usize = 0;
pub const K_M: usize = K_D + 4 * GROUP_ROWS;
pub const K_A: usize = K_M + 4 * GROUP_ROWS;
pub const K_B: usize = K_A + (QK_K / 16) * 2 * 2 * GROUP_ROWS;
pub const K_Q: usize = K_B + (QK_K / 32) * 2 * 2 * GROUP_ROWS;
/// Bytes per k group block (8 rows × 256 weights).
pub const K_GROUP_BYTES: usize = K_Q + QK_K * GROUP_ROWS;

/// Fewest prefill tokens for which repacking a `Q8_0` group beats the 1-row tiles.
pub const Q8_0_GROUP_MIN_TOKENS: usize = 3;
/// The same for the 1-, 2- and ternary-bit formats.
pub const LOWBIT_GROUP_MIN_TOKENS: usize = 5;
/// The same for the K-quants.
pub const K_GROUP_MIN_TOKENS: usize = 4;

/// Rewrite exactly [`GROUP_ROWS`] equal-length rows into `out` (whole group blocks).
pub type RepackFn = fn(rows: &[&[u8]], out: &mut [u8]);

fn check(rows: &[&[u8]], block_bytes: usize, out_per_block: usize, out: &[u8]) -> usize {
    assert_eq!(rows.len(), GROUP_ROWS, "a group is {GROUP_ROWS} rows");
    let nb = rows[0].len() / block_bytes;
    assert!(
        rows.iter().all(|r| r.len() == nb * block_bytes) && out.len() == nb * out_per_block,
        "repack: rows of {} B into {} B",
        rows[0].len(),
        out.len()
    );
    nb
}

/// Interleave row `r`'s `n` bytes `v` (whole 4-byte steps) at `dst` (the steps' start).
#[inline]
fn put_steps(dst: &mut [u8], r: usize, v: &[u8]) {
    for (k, q) in v.chunks_exact(4).enumerate() {
        let o = k * GROUP_ROWS * 4 + 4 * r;
        dst[o..o + 4].copy_from_slice(q);
    }
}

/// The q8 layout from any "scale × code" format.
fn repack_codes(rows: &[&[u8]], block_bytes: usize, block_elems: usize, codes: CodesFn, out: &mut [u8]) {
    let subs = block_elems / GROUP_ELEMS;
    let nb = check(rows, block_bytes, subs * GROUP_BLOCK_BYTES, out);
    let mut c = vec![0i8; block_elems];
    for (r, row) in rows.iter().enumerate() {
        for (b, blk) in row.chunks_exact(block_bytes).enumerate().take(nb) {
            let d = codes(blk, &mut c);
            for (s, q) in c.chunks_exact(GROUP_ELEMS).enumerate() {
                let g = &mut out[(b * subs + s) * GROUP_BLOCK_BYTES..][..GROUP_BLOCK_BYTES];
                g[4 * r..4 * r + 4].copy_from_slice(&d.to_le_bytes());
                let bytes: [u8; GROUP_ELEMS] = core::array::from_fn(|i| q[i] as u8);
                put_steps(&mut g[GROUP_ROWS * 4..], r, &bytes);
            }
        }
    }
}

/// The k layout from a K-quant format.
fn repack_k(rows: &[&[u8]], block_bytes: usize, unpack: KUnpackFn, out: &mut [u8]) {
    let nb = check(rows, block_bytes, K_GROUP_BYTES, out);
    for (r, row) in rows.iter().enumerate() {
        for (b, blk) in row.chunks_exact(block_bytes).enumerate().take(nb) {
            let k = unpack(blk);
            let g = &mut out[b * K_GROUP_BYTES..][..K_GROUP_BYTES];
            g[K_D + 4 * r..K_D + 4 * r + 4].copy_from_slice(&k.d.to_le_bytes());
            g[K_M + 4 * r..K_M + 4 * r + 4].copy_from_slice(&k.m.to_le_bytes());
            for (j, &a) in k.a.iter().enumerate() {
                let o = K_A + j * 4 * GROUP_ROWS + 4 * r;
                g[o..o + 2].copy_from_slice(&a.to_le_bytes());
                g[o + 2..o + 4].copy_from_slice(&a.to_le_bytes());
            }
            for p in 0..QK_K / 32 {
                let o = K_B + p * 4 * GROUP_ROWS + 4 * r;
                g[o..o + 2].copy_from_slice(&k.b[2 * p].to_le_bytes());
                g[o + 2..o + 4].copy_from_slice(&k.b[2 * p + 1].to_le_bytes());
            }
            put_steps(&mut g[K_Q..], r, &k.u);
        }
    }
}

pub fn repack_q8_0(rows: &[&[u8]], out: &mut [u8]) {
    repack_codes(rows, BLOCK_Q8_0_BYTES, QK8_0, q8_0_codes, out)
}
pub fn repack_q1_0(rows: &[&[u8]], out: &mut [u8]) {
    repack_codes(rows, BLOCK_Q1_0_BYTES, QK1_0, q1_0_codes, out)
}
pub fn repack_pq2_0(rows: &[&[u8]], out: &mut [u8]) {
    repack_codes(rows, BLOCK_PQ2_0_BYTES, QK_PQ2_0, pq2_0_codes, out)
}
pub fn repack_ptq1_0(rows: &[&[u8]], out: &mut [u8]) {
    repack_codes(rows, BLOCK_PTQ1_0_BYTES, QK_PTQ1_0, ptq1_0_codes, out)
}
pub fn repack_q4_k(rows: &[&[u8]], out: &mut [u8]) {
    repack_k(rows, BLOCK_Q4_K_BYTES, unpack_q4_k, out)
}
pub fn repack_q5_k(rows: &[&[u8]], out: &mut [u8]) {
    repack_k(rows, BLOCK_Q5_K_BYTES, unpack_q5_k, out)
}
pub fn repack_q6_k(rows: &[&[u8]], out: &mut [u8]) {
    repack_k(rows, BLOCK_Q6_K_BYTES, unpack_q6_k, out)
}

#[cfg(test)]
#[path = "repack_tests.rs"]
mod tests;
