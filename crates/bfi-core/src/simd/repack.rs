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

/// k layout offsets inside a group block of `rows` rows (`d` first): `m`, the scales
/// `a`, the offsets `b`, the values, and the block's bytes.
pub const fn k_m(rows: usize) -> usize {
    4 * rows
}
pub const fn k_a(rows: usize) -> usize {
    k_m(rows) + 4 * rows
}
pub const fn k_b(rows: usize) -> usize {
    k_a(rows) + (QK_K / 16) * 2 * 2 * rows
}
pub const fn k_q(rows: usize) -> usize {
    k_b(rows) + (QK_K / 32) * 2 * 2 * rows
}
pub const fn k_bytes(rows: usize) -> usize {
    k_q(rows) + QK_K * rows
}
/// The same offsets for [`GROUP_ROWS`] rows, inside one [`K_GROUP_BYTES`] group block.
pub const K_D: usize = 0;
pub const K_M: usize = k_m(GROUP_ROWS);
pub const K_A: usize = k_a(GROUP_ROWS);
pub const K_B: usize = k_b(GROUP_ROWS);
pub const K_Q: usize = k_q(GROUP_ROWS);
/// Bytes per k group block (8 rows × 256 weights).
pub const K_GROUP_BYTES: usize = k_bytes(GROUP_ROWS);

/// Rewrite one group's equal-length rows ([`GROUP_ROWS`], or a wide group's
/// `simd::wide::WIDE_ROWS`) into `out` (whole group blocks).
pub type RepackFn = fn(rows: &[&[u8]], out: &mut [u8]);

fn check<const R: usize>(rows: &[&[u8]], block_bytes: usize, out_per_block: usize, out: &[u8]) -> usize {
    assert_eq!(rows.len(), R, "a group is {R} rows");
    let nb = rows[0].len() / block_bytes;
    assert!(
        rows.iter().all(|r| r.len() == nb * block_bytes) && out.len() == nb * out_per_block,
        "repack: rows of {} B into {} B",
        rows[0].len(),
        out.len()
    );
    nb
}

/// Interleave row `r`'s bytes `v` (whole 4-byte steps) at `dst` (the steps' start) of a
/// group of `R` rows.
#[inline]
pub(super) fn put_steps<const R: usize>(dst: &mut [u8], r: usize, v: &[u8]) {
    for (k, q) in v.chunks_exact(4).enumerate() {
        let o = k * R * 4 + 4 * r;
        dst[o..o + 4].copy_from_slice(q);
    }
}

/// Bytes per `smmla` chunk of a row in the q8 mm layout ([`put_mm`]).
pub const MM_CHUNK: usize = 8;

/// Row `r`'s 32 codes `v` in the q8 **mm** layout (the `smmla` group kernels, i8mm):
/// per 8-byte chunk `c` and row pair `p`, 16 bytes `[row 2p chunk c, row 2p+1 chunk c]`
/// at `(4c + p) · 16` — one `smmla` weight operand each. Same size as the step layout.
#[inline]
#[allow(dead_code)]
pub(super) fn put_mm(dst: &mut [u8], r: usize, v: &[u8]) {
    let pairs = GROUP_ROWS / 2;
    for (c, q) in v.chunks_exact(MM_CHUNK).enumerate() {
        let o = (c * pairs + r / 2) * 2 * MM_CHUNK + (r % 2) * MM_CHUNK;
        dst[o..o + MM_CHUNK].copy_from_slice(q);
    }
}

/// How a q8-layout group places one row's 32 codes after its rows' scales.
pub(super) type PutFn = fn(dst: &mut [u8], r: usize, v: &[u8]);

/// The q8 layout from any "scale × code" format (the 4-byte step layout).
fn repack_codes(rows: &[&[u8]], block_bytes: usize, block_elems: usize, codes: CodesFn, out: &mut [u8]) {
    repack_codes_as::<GROUP_ROWS>(rows, block_bytes, block_elems, codes, put_steps::<GROUP_ROWS>, out)
}

/// The q8 layout (scales, then codes placed by `put`) of `R` rows from any "scale × code"
/// format.
pub(super) fn repack_codes_as<const R: usize>(rows: &[&[u8]], block_bytes: usize, block_elems: usize, codes: CodesFn, put: PutFn, out: &mut [u8]) {
    let subs = block_elems / GROUP_ELEMS;
    let bytes_per_sub = R * 4 + R * GROUP_ELEMS;
    let nb = check::<R>(rows, block_bytes, subs * bytes_per_sub, out);
    let mut c = vec![0i8; block_elems];
    for (r, row) in rows.iter().enumerate() {
        for (b, blk) in row.chunks_exact(block_bytes).enumerate().take(nb) {
            let d = codes(blk, &mut c);
            for (s, q) in c.chunks_exact(GROUP_ELEMS).enumerate() {
                let g = &mut out[(b * subs + s) * bytes_per_sub..][..bytes_per_sub];
                g[4 * r..4 * r + 4].copy_from_slice(&d.to_le_bytes());
                let bytes: [u8; GROUP_ELEMS] = core::array::from_fn(|i| q[i] as u8);
                put(&mut g[R * 4..], r, &bytes);
            }
        }
    }
}

/// The k layout of `R` rows from a K-quant format.
pub(super) fn repack_k<const R: usize>(rows: &[&[u8]], block_bytes: usize, unpack: KUnpackFn, out: &mut [u8]) {
    let nb = check::<R>(rows, block_bytes, k_bytes(R), out);
    for (r, row) in rows.iter().enumerate() {
        for (b, blk) in row.chunks_exact(block_bytes).enumerate().take(nb) {
            let k = unpack(blk);
            let g = &mut out[b * k_bytes(R)..][..k_bytes(R)];
            g[K_D + 4 * r..K_D + 4 * r + 4].copy_from_slice(&k.d.to_le_bytes());
            g[k_m(R) + 4 * r..k_m(R) + 4 * r + 4].copy_from_slice(&k.m.to_le_bytes());
            for (j, &a) in k.a.iter().enumerate() {
                let o = k_a(R) + j * 4 * R + 4 * r;
                g[o..o + 2].copy_from_slice(&a.to_le_bytes());
                g[o + 2..o + 4].copy_from_slice(&a.to_le_bytes());
            }
            for p in 0..QK_K / 32 {
                let o = k_b(R) + p * 4 * R + 4 * r;
                g[o..o + 2].copy_from_slice(&k.b[2 * p].to_le_bytes());
                g[o + 2..o + 4].copy_from_slice(&k.b[2 * p + 1].to_le_bytes());
            }
            put_steps::<R>(&mut g[k_q(R)..], r, &k.u);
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
/// The q8 **mm** layout ([`put_mm`]) of the four q8 formats, for the `smmla` group
/// kernels; the scales and each row's codes are the step layout's, only placed apart.
/// Read through `quant_table!`'s `q8_repacks` arm of the arm64 i8mm table
/// (`neon::KERNELS_I8MM`); `dead_code` is allowed for the targets without that table.
#[allow(dead_code)]
pub fn repack_q8_0_mm(rows: &[&[u8]], out: &mut [u8]) {
    repack_codes_as::<GROUP_ROWS>(rows, BLOCK_Q8_0_BYTES, QK8_0, q8_0_codes, put_mm, out)
}
#[allow(dead_code)]
pub fn repack_q1_0_mm(rows: &[&[u8]], out: &mut [u8]) {
    repack_codes_as::<GROUP_ROWS>(rows, BLOCK_Q1_0_BYTES, QK1_0, q1_0_codes, put_mm, out)
}
#[allow(dead_code)]
pub fn repack_pq2_0_mm(rows: &[&[u8]], out: &mut [u8]) {
    repack_codes_as::<GROUP_ROWS>(rows, BLOCK_PQ2_0_BYTES, QK_PQ2_0, pq2_0_codes, put_mm, out)
}
#[allow(dead_code)]
pub fn repack_ptq1_0_mm(rows: &[&[u8]], out: &mut [u8]) {
    repack_codes_as::<GROUP_ROWS>(rows, BLOCK_PTQ1_0_BYTES, QK_PTQ1_0, ptq1_0_codes, put_mm, out)
}
pub fn repack_q4_k(rows: &[&[u8]], out: &mut [u8]) {
    repack_k::<GROUP_ROWS>(rows, BLOCK_Q4_K_BYTES, unpack_q4_k, out)
}
pub fn repack_q5_k(rows: &[&[u8]], out: &mut [u8]) {
    repack_k::<GROUP_ROWS>(rows, BLOCK_Q5_K_BYTES, unpack_q5_k, out)
}
pub fn repack_q6_k(rows: &[&[u8]], out: &mut [u8]) {
    repack_k::<GROUP_ROWS>(rows, BLOCK_Q6_K_BYTES, unpack_q6_k, out)
}

#[cfg(test)]
#[path = "repack_tests.rs"]
mod tests;
