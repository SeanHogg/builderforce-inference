//! 16-row group kernels on AMX int8 tiles ([`super::amx`]): 16 repacked weight rows × up to
//! 16 tokens per product, a panel holding the activations tile by tile ([`Q8_PANEL`]). A step
//! of a wide group, 4 weights of each of 16 rows, is a weight tile's row as it stands.
//!
//! Each cell is the 1-row tile's exact integer, and the epilogues are the VNNI kernels' own
//! ([`super::vnni_wide`]), so the outputs are the tile's bit for bit:
//! - **q8**: one product per 32 weights, whose scale every sum meets on its own.
//! - **k**: a product per 32 (or 16) weights would leave the tile half (or three quarters)
//!   empty and an i32 multiply per cell to do. Instead the repack multiplies the integer
//!   scale in: `a·u = 64·h + l` with `h ∈ [−64, 64]` and `l ∈ [0, 63]` (`|a·u| ≤ 4096`), two
//!   planes of signed bytes. Whole 256-weight blocks then need no scale until the end,
//!   `Σ a·u·y = 64 · Σ h·y + Σ l·y`. `Q6_K` codes go in as `u − 32`, so that sum is
//!   already `k_fold_merged`'s `S + M`.
//!
//! A block's products are started before the previous block's epilogue ([`ahead`]): 16
//! tokens' epilogues are more instructions than the core looks ahead, so in plain order the
//! tile unit would wait for them and they for it.

use core::arch::x86_64::*;

use super::amx::{configure, plane_products, product, Cells, TILE_ROWS, TILE_ROW_BYTES};
use super::expand512;
use super::repack512::{self, each_block, put, Q8_BYTES};
use super::vnni_wide::{fold_k, fold_q8, load64, store_k, store_q8, wide_ps, Q4_K_EXPAND_MIN_TOKENS, Q6_K_EXPAND_MIN_TOKENS, Q8_EXPAND_MIN_TOKENS};
use crate::simd::act::{BlockQ8K, BlockQ8_0};
use crate::simd::layout::{self as fmt, Layout};
use crate::simd::repack::{k_a, k_b, k_bytes, k_m, k_q, put_steps, repack_codes_as, RepackFn};
use crate::simd::wide::{expand_blocks, wide_blocks_upto, Expand, ExpandFn, PanelBlock, PanelShape, TaskState, WideFn, WideGroup, K_HEAD, Q8_HEAD, WIDE_ROWS};
use bfi_gguf::{
    pq2_0_codes, ptq1_0_codes, BLOCK_PQ2_0_BYTES, BLOCK_PTQ1_0_BYTES, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, QK8_0,
    QK_K, QK_PQ2_0, QK_PTQ1_0, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0,
};

/// A k block: `d`, `m` and the offsets as `repack_k` lays them out (its scales are inside
/// the codes here), then the `h` plane and the `l` plane.
const B: usize = k_a(WIDE_ROWS);
const PLANE: usize = QK_K * WIDE_ROWS;
const H: usize = B + QK_K / 32 * 64;
const L: usize = H + PLANE;
const K_BYTES: usize = L + PLANE;

/// A panel's codes are activation tiles as they stand: 16 tokens' rows of one product, one
/// after the other. A full panel's start on a cache line, so no tile row crosses two (on a
/// Xeon 6975P-C a k block's four activation tiles load in 12 ns so, in 56 from the tokens' own
/// blocks: run 51865225834).
const Q8_PANEL: PanelShape = PanelShape { tokens: TILE_ROWS, run: QK8_0 / 4 };
const K_PANEL: PanelShape = PanelShape { tokens: TILE_ROWS, run: TILE_ROW_BYTES / 4 };

const fn q8_entry(type_id: u32, repack: RepackFn, expand: Option<Expand>) -> WideGroup {
    WideGroup { type_id, repack, dot: |p, x, o| unsafe { q8(p, x, o) }, panel: Q8_PANEL, hold: TaskState::none, group_bytes: Q8_BYTES, expand }
}

const fn k_entry(type_id: u32, repack: RepackFn, dot: WideFn, expand: Option<Expand>) -> WideGroup {
    WideGroup { type_id, repack, dot, panel: K_PANEL, hold: TaskState::none, group_bytes: K_BYTES, expand }
}

const fn expand(expand: ExpandFn, min_tokens: usize) -> Option<Expand> {
    Some(Expand { expand, min_tokens })
}

/// The wide kernels, by type. SAFETY of the table and its closures: `super::prefill`
/// returns it only after `amx::amx_int8()` held.
pub(super) static WIDE: [WideGroup; 7] = [
    q8_entry(TYPE_Q8_0, |r, o| unsafe { repack512::q8_0_from::<0>(r, o) }, expand(|g, o| unsafe { expand512::q8_0::<0>(g, o) }, Q8_EXPAND_MIN_TOKENS)),
    q8_entry(TYPE_Q1_0, |r, o| unsafe { repack512::q1_0_from::<0>(r, o) }, None),
    q8_entry(TYPE_PQ2_0, |r, o| repack_codes_as::<WIDE_ROWS>(r, BLOCK_PQ2_0_BYTES, QK_PQ2_0, pq2_0_codes, put_steps::<WIDE_ROWS>, o), None),
    q8_entry(TYPE_PTQ1_0, |r, o| repack_codes_as::<WIDE_ROWS>(r, BLOCK_PTQ1_0_BYTES, QK_PTQ1_0, ptq1_0_codes, put_steps::<WIDE_ROWS>, o), None),
    k_entry(
        TYPE_Q4_K,
        |r, o| unsafe { planes::<0>(r, BLOCK_Q4_K_BYTES, |r, o| repack512::q4_k(r, o), o) },
        |p, x, o| unsafe { k::<false>(p, x, o) },
        expand(|g, o| unsafe { expand_planes::<0>(&fmt::Q4_K, g, |g, o| expand512::q4_k(g, o), o) }, Q4_K_EXPAND_MIN_TOKENS),
    ),
    k_entry(TYPE_Q5_K, |r, o| unsafe { planes::<0>(r, BLOCK_Q5_K_BYTES, |r, o| repack512::q5_k(r, o), o) }, |p, x, o| unsafe { k::<false>(p, x, o) }, None),
    k_entry(
        TYPE_Q6_K,
        |r, o| unsafe { planes::<32>(r, BLOCK_Q6_K_BYTES, |r, o| repack512::q6_k(r, o), o) },
        |p, x, o| unsafe { k::<true>(p, x, o) },
        expand(|g, o| unsafe { expand_planes::<32>(&fmt::Q6_K, g, |g, o| expand512::q6_k(g, o), o) }, Q6_K_EXPAND_MIN_TOKENS),
    ),
];

/// One block of the k layout, aligned for 64-byte loads.
#[repr(C, align(64))]
struct KBlock16([u8; k_bytes(WIDE_ROWS)]);

impl KBlock16 {
    const ZERO: Self = KBlock16([0; k_bytes(WIDE_ROWS)]);

    /// This block in the plane layout, `ZERO` taken from every code.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    fn split<const ZERO: i8>(&self, g: &mut [u8]) {
        let (byte, low, zero) = (_mm512_set1_epi16(0xFF), _mm512_set1_epi16(63), _mm512_set1_epi8(ZERO));
        let t = &self.0;
        g[..k_m(WIDE_ROWS) + 4 * WIDE_ROWS].copy_from_slice(&t[..k_m(WIDE_ROWS) + 4 * WIDE_ROWS]);
        g[B..H].copy_from_slice(&t[k_b(WIDE_ROWS)..k_q(WIDE_ROWS)]);
        for step in 0..QK_K / 4 {
            // SAFETY: 64 bytes at each offset of the k block (`repack::k_a`, `k_q`).
            let (a, u) = unsafe { (load64(t.as_ptr().add(k_a(WIDE_ROWS) + 64 * (step / 4))), load64(t.as_ptr().add(k_q(WIDE_ROWS) + 64 * step))) };
            let u = _mm512_sub_epi8(u, zero);
            // The products of the even and of the odd bytes, `a` in both i16 of a lane.
            let even = _mm512_mullo_epi16(a, _mm512_srai_epi16::<8>(_mm512_slli_epi16::<8>(u)));
            let odd = _mm512_mullo_epi16(a, _mm512_srai_epi16::<8>(u));
            let join = |e: __m512i, o: __m512i| _mm512_or_si512(_mm512_and_si512(e, byte), _mm512_slli_epi16::<8>(o));
            put(g, H + 64 * step, join(_mm512_srai_epi16::<6>(even), _mm512_srai_epi16::<6>(odd)));
            put(g, L + 64 * step, join(_mm512_and_si512(even, low), _mm512_and_si512(odd, low)));
        }
    }
}

/// 16 K-quant rows into the plane layout, through `one` (a block of each row into the k
/// layout), `ZERO` taken from every code.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn planes<const ZERO: i8>(rows: &[&[u8]], block_bytes: usize, one: fn(&[&[u8]], &mut [u8]), out: &mut [u8]) {
    let mut t = KBlock16::ZERO;
    each_block(rows, block_bytes, K_BYTES, out, |blocks, g| {
        // SAFETY: `each_block` gives `block_bytes` readable bytes per row.
        let block: [&[u8]; WIDE_ROWS] = blocks.map(|p| unsafe { core::slice::from_raw_parts(p, block_bytes) });
        one(&block, &mut t.0);
        t.split::<ZERO>(g);
    });
}

/// A stored K-quant group into what [`planes`] makes of its rows, through `one` (a stored
/// block into the k layout).
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn expand_planes<const ZERO: i8>(layout: &Layout, group: &[u8], one: fn(&[u8], &mut [u8]), out: &mut [u8]) {
    expand_blocks(layout, group, K_BYTES, out);
    let mut t = KBlock16::ZERO;
    for (stored, g) in group.chunks_exact(layout.group_bytes()).zip(out.chunks_exact_mut(K_BYTES)) {
        one(stored, &mut t.0);
        t.split::<ZERO>(g);
    }
}

/// `fold(b, sums of b)` for every block in order, `tile(b + 1, ..)` started before it.
#[inline(always)]
fn ahead<S: Copy>(nb: usize, zero: S, mut tile: impl FnMut(usize, &mut S), mut fold: impl FnMut(usize, &S)) {
    let mut sums = [zero; 2];
    if nb > 0 {
        tile(0, &mut sums[0]);
    }
    for b in 0..nb {
        if b + 1 < nb {
            tile(b + 1, &mut sums[(b + 1) % 2]);
        }
        fold(b, &sums[b % 2]);
    }
}

/// The q8 kernel (see the module doc). SAFETY (caller): `amx::amx_int8()` held.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn q8(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
    let (n, words) = (out.len(), <BlockQ8_0 as PanelBlock>::WORDS);
    let nb = wide_blocks_upto::<BlockQ8_0>(TILE_ROWS, packed, Q8_BYTES, panel, n);
    let mut acc = [_mm512_setzero_ps(); TILE_ROWS];
    // SAFETY (whole body): the caller's; `wide_blocks_upto` checked both slices: group block
    // b is Q8_BYTES at p, panel block b is words · n words at y, its n rows of 32 codes
    // after the head.
    unsafe {
        let _tiles = configure(n, QK8_0 / 4);
        let at = |b: usize| (packed.as_ptr().add(b * Q8_BYTES), panel.as_ptr().add(b * words * n));
        let tile = |b: usize, s: &mut Cells| {
            let (p, y) = at(b);
            product(y.add(Q8_HEAD * n).cast(), QK8_0, p.add(64), s);
        };
        ahead(nb, Cells([[0; 16]; TILE_ROWS]), tile, |b, s| {
            let (p, y) = at(b);
            let d = _mm512_loadu_ps(p.cast());
            for (t, acc) in acc.iter_mut().enumerate().take(n) {
                fold_q8(acc, d, *y.add(t), _mm512_load_si512(s.0[t].as_ptr().cast()));
            }
        });
    }
    store_q8(out, &acc);
}

/// The k kernel (see the module doc). SAFETY (caller): `amx::amx_int8()` held.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn k<const MERGE: bool>(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]) {
    let (n, words) = (out.len(), <BlockQ8K as PanelBlock>::WORDS);
    let nb = wide_blocks_upto::<BlockQ8K>(TILE_ROWS, packed, K_BYTES, panel, n);
    let mut acc = [[_mm512_setzero_pd(); 2]; TILE_ROWS];
    // SAFETY (whole body): as `q8`; a panel block's head is the scales, then 8 words of sums
    // per token, and its codes are four tiles of n rows of 64.
    unsafe {
        let _tiles = configure(n, 16);
        let at = |b: usize| (packed.as_ptr().add(b * K_BYTES), panel.as_ptr().add(b * words * n));
        let tile = |b: usize, s: &mut [Cells; 2]| {
            let (g, y) = at(b);
            plane_products(y.add(K_HEAD * n).cast(), n, [g.add(H), g.add(L)], s);
        };
        ahead(nb, [Cells([[0; 16]; TILE_ROWS]); 2], tile, |b, s| {
            let (g, y) = at(b);
            let (d, m) = (wide_ps(_mm512_loadu_ps(g.cast())), wide_ps(_mm512_loadu_ps(g.add(k_m(WIDE_ROWS)).cast())));
            for (t, acc) in acc.iter_mut().enumerate().take(n) {
                let cells = |p: usize| _mm512_load_si512(s[p].0[t].as_ptr().cast());
                let sum = _mm512_add_epi32(_mm512_slli_epi32::<6>(cells(0)), cells(1));
                let mut offsets = _mm512_setzero_si512();
                if !MERGE {
                    for p in 0..QK_K / 32 {
                        offsets = _mm512_dpwssd_epi32(offsets, load64(g.add(B + 64 * p)), _mm512_set1_epi32(*y.add((1 + p) * n + t) as i32));
                    }
                }
                fold_k::<MERGE>(acc, (&d, &m), *y.add(t), sum, offsets);
            }
        });
    }
    store_k(out, &acc);
}
