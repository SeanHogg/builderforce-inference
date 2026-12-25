//! Weights stored as interleaved 16-row groups, so that a one-token step reads them in one
//! sequential stream with a full vector of rows per instruction.
//!
//! A group is [`LAYOUT_ROWS`] rows, its blocks in column order; four columns of all 16 rows
//! (a *step*) sit together, so one 4-byte activation broadcast feeds a whole step. Each
//! layout holds exactly the GGUF block's bits in the same number of bytes, and
//! [`Layout::read`] gives them back. The 4-bit parts store row `r` in the low and row `r + 8`
//! in the high nibble of ONE byte: `Σ byte·y − Σ low·y = 16·Σ high·y`, so a kernel needs no
//! shift per vector. Little endian throughout:
//!
//! - **`Q4_K`** (2304 B): `d` f16[16]; `dmin` f16[16]; four 48-byte triples of 6-bit values
//!   ([`put_six`]): the scales of sub-blocks 0..4 and 4..8 (row order), then the mins of
//!   sub-blocks 0..4 and 4..8 (vector `i` = rows `4i..4i + 4`, four sub-blocks each); 64
//!   steps of 32 B, byte `4r + c` = row `r` low, row `r + 8` high.
//! - **`Q6_K`** (3360 B): `d` f16[16]; i8 scale[16 sub-blocks][16 rows]; 32 double steps of
//!   96 B: the two steps' low nibbles as above (32 B each), then their high bits, byte
//!   `4r + c`: bits 0..2 row `r`, 2..4 row `r + 8` of the first step, 4..6 and 6..8 of the
//!   second.
//! - **`Q8_0`** (544 B): `d` f16[16]; 8 steps of 64 B, row `r`'s codes at `4r`.
#![cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]

use std::sync::OnceLock;

use super::act::{ActBlock, BlockQ8K, BlockQ8_0};
use bfi_gguf::{
    unpack_scale_min_k4, BLOCK_Q4_K_BYTES, BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES, QK8_0, QK_K, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0,
};

/// Rows per group.
pub(crate) const LAYOUT_ROWS: usize = 16;
/// Rows that share a byte with the row [`HALF`] below them.
const HALF: usize = LAYOUT_ROWS / 2;
const LOW: u32 = 0x0f0f_0f0f;
const TWO: u32 = 0x0303_0303;

/// The 16 GGUF rows of a group.
pub(crate) type GroupRows<'a> = [&'a [u8]; LAYOUT_ROWS];

/// One weight type's interleaved form.
pub(crate) struct Layout {
    pub type_id: u32,
    /// A GGUF block's elements and bytes.
    pub block_elems: usize,
    pub block_bytes: usize,
    /// Block `b` of the 16 rows into its `16 · block_bytes` group bytes.
    pub write: fn(rows: &GroupRows<'_>, b: usize, out: &mut [u8]),
    /// Row `r`'s GGUF block back out of a group block.
    pub read: fn(group: &[u8], r: usize, out: &mut [u8]),
}

impl Layout {
    /// Bytes of one block column of a group.
    pub(crate) const fn group_bytes(&self) -> usize {
        LAYOUT_ROWS * self.block_bytes
    }

    /// A kernel's bounds: whole group blocks for exactly the activation row, or a panic.
    #[inline(always)]
    pub(super) fn check<B>(&self, group: &[u8], x: &[B]) {
        let (len, blocks) = (group.len(), x.len());
        assert!(len == blocks * self.group_bytes(), "layout kernel: {len} B of weights, {blocks} activation blocks");
    }

    /// 16 rows of whole blocks into one group.
    pub(crate) fn write_group(&self, rows: &GroupRows<'_>, out: &mut [u8]) {
        for (b, g) in out.chunks_exact_mut(self.group_bytes()).enumerate() {
            (self.write)(rows, b, g);
        }
    }

    /// Row `r` of a group, as GGUF bytes.
    pub(crate) fn read_row(&self, group: &[u8], r: usize, out: &mut [u8]) {
        for (g, blk) in group.chunks_exact(self.group_bytes()).zip(out.chunks_exact_mut(self.block_bytes)) {
            (self.read)(g, r, blk);
        }
    }
}

/// A group (whole group blocks) · one activation row: `out[r]` is row `r`'s dot, the type's
/// 1-row tile's result bit for bit.
pub(crate) type LayoutFn<B> = fn(group: &[u8], x: &[B], out: &mut [f32; LAYOUT_ROWS]);

/// A [`LayoutFn`] by the activation format it reads.
#[derive(Clone, Copy)]
pub(crate) enum LayoutDot {
    Q8K(LayoutFn<BlockQ8K>),
    Q8_0(LayoutFn<BlockQ8_0>),
}

/// An activation block some [`LayoutDot`] reads.
pub(crate) trait LayoutBlock: ActBlock {
    fn dot_of(dot: LayoutDot) -> Option<LayoutFn<Self>>;
}
impl LayoutBlock for BlockQ8K {
    fn dot_of(dot: LayoutDot) -> Option<LayoutFn<Self>> {
        match dot {
            LayoutDot::Q8K(f) => Some(f),
            LayoutDot::Q8_0(_) => None,
        }
    }
}
impl LayoutBlock for BlockQ8_0 {
    fn dot_of(dot: LayoutDot) -> Option<LayoutFn<Self>> {
        match dot {
            LayoutDot::Q8_0(f) => Some(f),
            LayoutDot::Q8K(_) => None,
        }
    }
}

/// A layout and this CPU's one-token kernel over it.
pub(crate) struct LayoutKernel {
    pub layout: &'static Layout,
    pub dot: LayoutDot,
}

/// The layouts this CPU has kernels for.
#[cfg(target_arch = "aarch64")]
fn best() -> &'static [LayoutKernel] {
    super::neon::layouts()
}

#[cfg(target_arch = "x86_64")]
fn best() -> &'static [LayoutKernel] {
    super::x86::layout512::layouts()
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn best() -> &'static [LayoutKernel] {
    &[]
}

/// Whether a `BFI_WEIGHT_LAYOUT` value keeps every weight in GGUF rows.
fn keeps_gguf(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("gguf"))
}

/// The layout a weight of GGML type `type_id` is stored in, `None` for GGUF rows: no kernel
/// on this CPU, `BFI_SIMD=scalar` or `BFI_WEIGHT_LAYOUT=gguf`.
pub(crate) fn of_type(type_id: u32) -> Option<&'static LayoutKernel> {
    static ACTIVE: OnceLock<&'static [LayoutKernel]> = OnceLock::new();
    let active = ACTIVE.get_or_init(|| {
        let forced = std::env::var("BFI_WEIGHT_LAYOUT").ok();
        if super::level() == super::SimdLevel::Scalar || keeps_gguf(forced.as_deref()) { &[] } else { best() }
    });
    active.iter().find(|k| k.layout.type_id == type_id)
}

pub(crate) static Q4_K: Layout =
    Layout { type_id: TYPE_Q4_K, block_elems: QK_K, block_bytes: BLOCK_Q4_K_BYTES, write: q4_k_write, read: q4_k_read };
pub(crate) static Q6_K: Layout =
    Layout { type_id: TYPE_Q6_K, block_elems: QK_K, block_bytes: BLOCK_Q6_K_BYTES, write: q6_k_write, read: q6_k_read };
pub(crate) static Q8_0: Layout =
    Layout { type_id: TYPE_Q8_0, block_elems: QK8_0, block_bytes: BLOCK_Q8_0_BYTES, write: q8_0_write, read: q8_0_read };

#[inline(always)]
fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}
#[inline(always)]
fn put(b: &mut [u8], at: usize, w: u32) {
    b[at..at + 4].copy_from_slice(&w.to_le_bytes());
}
/// The low (`hi == 0`) or high nibble of four bytes, one per byte.
#[inline(always)]
fn nibbles(w: u32, hi: usize) -> u32 {
    (w >> (4 * hi)) & LOW
}

/// Four vectors of 16 six-bit values in 48 bytes: `v[0..3]` whole, with two bits of `v[3]`
/// in the top of each.
fn put_six(v: &[[u8; 16]], out: &mut [u8]) {
    for i in 0..3 {
        for e in 0..16 {
            out[16 * i + e] = v[i][e] | (((v[3][e] >> (2 * i)) & 3) << 6);
        }
    }
}
/// Value `e` of vector `i` of [`put_six`]'s bytes.
fn six(p: &[u8], i: usize, e: usize) -> u8 {
    if i < 3 {
        p[16 * i + e] & 63
    } else {
        (p[e] >> 6) | ((p[16 + e] >> 6) << 2) | ((p[32 + e] >> 6) << 4)
    }
}

/// `Q4_K` group offsets: the scale triples, the min triples, the steps.
pub(crate) const Q4_K_SCALES: usize = 4 * LAYOUT_ROWS;
pub(crate) const Q4_K_MINS: usize = Q4_K_SCALES + 96;
pub(crate) const Q4_K_CODES: usize = Q4_K_MINS + 96;

/// Where step `s` (weights `4s..4s + 4`) of a `Q4_K` block is: its word, and which nibble.
#[inline(always)]
fn q4_k_step(s: usize) -> (usize, usize) {
    (16 + 32 * (s / 16) + 4 * (s % 8), (s / 8) % 2)
}

fn q4_k_write(rows: &GroupRows<'_>, b: usize, out: &mut [u8]) {
    let blk = rows.map(|r| &r[b * BLOCK_Q4_K_BYTES..][..BLOCK_Q4_K_BYTES]);
    let mut v = [[0u8; 16]; 16];
    for (r, q) in blk.iter().enumerate() {
        out[2 * r..2 * r + 2].copy_from_slice(&q[..2]);
        out[2 * (LAYOUT_ROWS + r)..][..2].copy_from_slice(&q[2..4]);
        let (sc, mn) = unpack_scale_min_k4(&q[4..16]);
        for j in 0..8 {
            v[j][r] = sc[j];
            v[8 + j / 4 * 4 + r / 4][4 * (r % 4) + j % 4] = mn[j];
        }
    }
    for (v, o) in v.chunks_exact(4).zip(out[Q4_K_SCALES..Q4_K_CODES].chunks_exact_mut(48)) {
        put_six(v, o);
    }
    for (s, o) in out[Q4_K_CODES..].chunks_exact_mut(4 * HALF).enumerate() {
        let (at, hi) = q4_k_step(s);
        for r in 0..HALF {
            put(o, 4 * r, nibbles(word(blk[r], at), hi) | nibbles(word(blk[r + HALF], at), hi) << 4);
        }
    }
}

fn q4_k_read(g: &[u8], r: usize, out: &mut [u8]) {
    out[..2].copy_from_slice(&g[2 * r..2 * r + 2]);
    out[2..4].copy_from_slice(&g[2 * (LAYOUT_ROWS + r)..][..2]);
    let sc: [u8; 8] = core::array::from_fn(|j| six(&g[Q4_K_SCALES + 48 * (j / 4)..], j % 4, r));
    let mn: [u8; 8] = core::array::from_fn(|j| six(&g[Q4_K_MINS + 48 * (j / 4)..], r / 4, 4 * (r % 4) + j % 4));
    // `unpack_scale_min_k4` undone: 6 bits of the first four, 4 + 2 bits of the others.
    let (s, m) = ([word(&sc, 0), word(&sc, 4)], [word(&mn, 0), word(&mn, 4)]);
    put(out, 4, s[0] | ((s[1] >> 4) & TWO) << 6);
    put(out, 8, m[0] | ((m[1] >> 4) & TWO) << 6);
    put(out, 12, (s[1] & LOW) | (m[1] & LOW) << 4);
    out[16..].fill(0);
    for (s, o) in g[Q4_K_CODES..].chunks_exact(4 * HALF).enumerate() {
        let (at, hi) = q4_k_step(s);
        let w = word(out, at) | nibbles(word(o, 4 * (r % HALF)), r / HALF) << (4 * hi);
        put(out, at, w);
    }
}

/// `Q6_K` group offsets: the scales, the double steps; bytes of a double step, and of its
/// nibbles.
pub(crate) const Q6_K_SCALES: usize = 2 * LAYOUT_ROWS;
pub(crate) const Q6_K_CODES: usize = Q6_K_SCALES + 256;
pub(crate) const Q6_K_STEP2: usize = 96;

/// Where step `s` of a `Q6_K` block is: its low bits' word and which nibble, its high bits'
/// word and shift.
#[inline(always)]
fn q6_k_step(s: usize) -> (usize, usize, usize, usize) {
    let (half, k, i) = (s / 32, s % 32 / 8, 4 * (s % 8));
    (64 * half + 32 * (k % 2) + i, k / 2, 128 + 32 * half + i, 2 * k)
}

fn q6_k_write(rows: &GroupRows<'_>, b: usize, out: &mut [u8]) {
    let blk = rows.map(|r| &r[b * BLOCK_Q6_K_BYTES..][..BLOCK_Q6_K_BYTES]);
    for (r, q) in blk.iter().enumerate() {
        out[2 * r..2 * r + 2].copy_from_slice(&q[208..210]);
        for j in 0..16 {
            out[Q6_K_SCALES + 16 * j + r] = q[192 + j];
        }
    }
    for (c, o) in out[Q6_K_CODES..].chunks_exact_mut(Q6_K_STEP2).enumerate() {
        let (codes, high) = o.split_at_mut(64);
        for r in 0..HALF {
            let mut top = 0;
            for odd in 0..2 {
                let (lo, hi, qh, shift) = q6_k_step(2 * c + odd);
                let (a, b) = (blk[r], blk[r + HALF]);
                put(codes, 32 * odd + 4 * r, nibbles(word(a, lo), hi) | nibbles(word(b, lo), hi) << 4);
                top |= (((word(a, qh) >> shift) & TWO) | ((word(b, qh) >> shift) & TWO) << 2) << (4 * odd);
            }
            put(high, 4 * r, top);
        }
    }
}

fn q6_k_read(g: &[u8], r: usize, out: &mut [u8]) {
    out.fill(0);
    out[208..210].copy_from_slice(&g[2 * r..2 * r + 2]);
    for j in 0..16 {
        out[192 + j] = g[Q6_K_SCALES + 16 * j + r];
    }
    let (at, second) = (4 * (r % HALF), r / HALF);
    for (c, o) in g[Q6_K_CODES..].chunks_exact(Q6_K_STEP2).enumerate() {
        for odd in 0..2 {
            let (lo, hi, qh, shift) = q6_k_step(2 * c + odd);
            let low = word(out, lo) | nibbles(word(o, 32 * odd + at), second) << (4 * hi);
            put(out, lo, low);
            let high = word(out, qh) | ((word(o, 64 + at) >> (4 * odd + 2 * second)) & TWO) << shift;
            put(out, qh, high);
        }
    }
}

/// `Q8_0` group offset of the steps.
pub(crate) const Q8_0_CODES: usize = 2 * LAYOUT_ROWS;

fn q8_0_write(rows: &GroupRows<'_>, b: usize, out: &mut [u8]) {
    for (r, row) in rows.iter().enumerate() {
        let q = &row[b * BLOCK_Q8_0_BYTES..][..BLOCK_Q8_0_BYTES];
        out[2 * r..2 * r + 2].copy_from_slice(&q[..2]);
        for s in 0..QK8_0 / 4 {
            put(out, Q8_0_CODES + 4 * (LAYOUT_ROWS * s + r), word(q, 2 + 4 * s));
        }
    }
}

fn q8_0_read(g: &[u8], r: usize, out: &mut [u8]) {
    out[..2].copy_from_slice(&g[2 * r..2 * r + 2]);
    for s in 0..QK8_0 / 4 {
        put(out, 2 + 4 * s, word(g, Q8_0_CODES + 4 * (LAYOUT_ROWS * s + r)));
    }
}

#[cfg(test)]
#[path = "layout_tests.rs"]
mod tests;
