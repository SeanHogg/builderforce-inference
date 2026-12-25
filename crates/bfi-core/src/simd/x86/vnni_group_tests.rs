//! The VNNI group kernels ([`super`]) against the AVX2 group kernels (the AVX2 table's
//! width dispatch, `super::super::group_*`) and an exact scalar reference, bit for bit.
//! Every test returns early (with a note) on a CPU without the variant's features.

use bfi_gguf::{
    lookup_type, pq2_0_codes, ptq1_0_codes, q1_0_codes, q8_0_codes, synthetic_blocks, synthetic_floats, unpack_q4_k,
    unpack_q5_k, unpack_q6_k, CodesFn, KUnpackFn, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K,
    TYPE_Q8_0,
};

use super::super::vnni::{avx512_vnni, avx_vnni};
use super::super::{group_k, group_k_sum4, group_q8, group_q8_small};
use super::*;
use crate::simd::act::{quantize_rows, ActBlock, BlockQ8K, BlockQ8_0};
use crate::simd::repack::{
    repack_pq2_0, repack_ptq1_0, repack_q1_0, repack_q4_k, repack_q5_k, repack_q6_k, repack_q8_0, RepackFn,
    GROUP_BLOCK_BYTES, GROUP_ELEMS, GROUP_ROWS, K_A, K_GROUP_BYTES,
};
use crate::simd::tests::skip_note;
use crate::simd::tile::{k_fold, k_fold_merged, MAX_TILE_TOKENS};
use crate::simd::GroupFn;

width_dispatch!(group vex_q8, BlockQ8_0, q8_group_avx_vnni);
width_dispatch!(group zmm_q8, BlockQ8_0, q8_group_avx512_vnni);
width_dispatch!(group vex_k_pair, BlockQ8K, k_group_avx_vnni, true, false);
width_dispatch!(group vex_k_merged, BlockQ8K, k_group_avx_vnni, false, true);
width_dispatch!(group evex_k_pair, BlockQ8K, k_group_avx512_vnni, true, false);
width_dispatch!(group evex_k_merged, BlockQ8K, k_group_avx512_vnni, false, true);

/// Token counts: every width, one past the widest tile, and two full tiles plus one.
const TOKEN_COUNTS: [usize; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 17];
/// Weight-byte patterns (applied to a format's code bytes, its f16 scales kept).
const WEIGHT_PATTERNS: usize = 7;
/// Activation patterns in the quantizer's range: keep, all 127, all −127, ±127.
const QUANT_EDGES: usize = 4;
/// Two more over the full int8 range: all −128, alternating 127 / −128.
const ALL_EDGES: usize = 6;

/// Pattern `p`'s byte `k` (`random`: the generator's byte).
fn weight_byte(p: usize, k: usize, random: u8) -> u8 {
    match p {
        0 => random,
        1 => 0x80,
        2 => 0x7F,
        3 => 0x81,
        4 => 0xFF,
        5 => 0x00,
        _ => [0xFF, 0x00][k % 2],
    }
}

/// Activation pattern `e`'s byte `k`.
fn act_byte(e: usize, k: usize, q: i8) -> i8 {
    match e {
        0 => q,
        1 => 127,
        2 => -127,
        3 => [127, -127][k % 2],
        4 => -128,
        _ => [127, -128][k % 2],
    }
}

/// An activation block whose bytes a test may rewrite.
trait EditActs: ActBlock {
    fn edit(&mut self, e: usize);
    fn set_scale(&mut self, d: f32);
}

impl EditActs for BlockQ8_0 {
    fn set_scale(&mut self, d: f32) {
        self.d = d;
    }
    fn edit(&mut self, e: usize) {
        for (k, q) in self.qs.iter_mut().enumerate() {
            *q = act_byte(e, k, *q);
        }
    }
}

impl EditActs for BlockQ8K {
    fn set_scale(&mut self, d: f32) {
        self.d = d;
    }
    fn edit(&mut self, e: usize) {
        for (k, q) in self.qs.iter_mut().enumerate() {
            *q = act_byte(e, k, *q);
        }
        for (s, q) in self.bsums.iter_mut().zip(self.qs.chunks_exact(16)) {
            *s = q.iter().map(|&v| i16::from(v)).sum();
        }
    }
}

/// One weight format under test.
struct Fmt {
    id: u32,
    repack: RepackFn,
    /// The code bytes of a block the weight patterns rewrite (`None`: random only).
    codes: Option<core::ops::Range<usize>>,
}

/// 8 rows of `nb` blocks (pattern `p`), and their repacked group.
fn weights(f: &Fmt, nb: usize, p: usize, seed: u32, group_bytes: usize) -> (Vec<u8>, Vec<u8>) {
    let ty = lookup_type(f.id).unwrap();
    let mut w = synthetic_blocks(f.id, GROUP_ROWS * nb, seed).unwrap();
    if let Some(r) = &f.codes {
        for blk in w.chunks_exact_mut(ty.block_bytes) {
            for (k, b) in blk[r.clone()].iter_mut().enumerate() {
                *b = weight_byte(p, k, *b);
            }
        }
    }
    let rows: Vec<&[u8]> = w.chunks_exact(nb * ty.block_bytes).collect();
    let mut packed = vec![0u8; group_len(f.id, nb, group_bytes)];
    (f.repack)(&rows, &mut packed);
    (w, packed)
}

/// Repacked bytes of 8 rows of `nb` blocks of `id`: one group block per activation block.
fn group_len(id: u32, nb: usize, group_bytes: usize) -> usize {
    let ty = lookup_type(id).unwrap();
    let act_elems = if group_bytes == K_GROUP_BYTES { 256 } else { GROUP_ELEMS };
    nb * ty.block_elems / act_elems * group_bytes
}

/// `n_tok` tokens of `per_tok` activation blocks at stride `per_tok + 1`, pattern `e`.
fn acts<B: EditActs>(per_tok: usize, n_tok: usize, e: usize, seed: u32) -> (Vec<B>, usize) {
    let stride = per_tok + 1;
    let mut xs = vec![B::ZERO; n_tok * stride];
    for t in 0..n_tok {
        let x = synthetic_floats(per_tok * B::ELEMS, seed + 7 * t as u32);
        let mut q = quantize_rows::<B>(&x, 1, per_tok * B::ELEMS);
        for (i, b) in q.iter_mut().enumerate() {
            b.edit(e);
            // A zero activation scale on one block of every third token.
            if i == 1 && t % 3 == 0 {
                b.set_scale(0.0);
            }
        }
        xs[t * stride..t * stride + per_tok].copy_from_slice(&q);
    }
    (xs, stride)
}

/// `f` over `n_tok` tokens in tiles of `width`, as bits.
fn run<B>(f: GroupFn<B>, packed: &[u8], xs: &[B], stride: usize, n_tok: usize, width: usize) -> Vec<[u32; GROUP_ROWS]> {
    let mut out = vec![[f32::NAN; GROUP_ROWS]; n_tok];
    for t0 in (0..n_tok).step_by(width) {
        let n = width.min(n_tok - t0);
        f(packed, &xs[t0 * stride..], stride, &mut out[t0..t0 + n]);
    }
    out.iter().map(|o| o.map(f32::to_bits)).collect()
}

/// Row · token as every q8 group kernel folds it: per 32-weight sub-block,
/// `acc = fma(d_w · d_y, Σ w·y, acc)` in f32, `Σ w·y` the exact integer.
fn q8_reference(id: u32, codes: CodesFn, row: &[u8], xs: &[BlockQ8_0]) -> u32 {
    let ty = lookup_type(id).unwrap();
    let subs = ty.block_elems / GROUP_ELEMS;
    let mut c = vec![0i8; ty.block_elems];
    let mut acc = 0.0f32;
    for (b, blk) in row.chunks_exact(ty.block_bytes).enumerate() {
        let d = codes(blk, &mut c);
        for (s, q) in c.chunks_exact(GROUP_ELEMS).enumerate() {
            let x = &xs[b * subs + s];
            let dot: i32 = q.iter().zip(&x.qs).map(|(&w, &y)| i32::from(w) * i32::from(y)).sum();
            acc = (d * x.d).mul_add(dot as f32, acc);
        }
    }
    acc.to_bits()
}

/// Row · token as every k group kernel folds it: the exact `S`, `M` per block through
/// `tile::k_fold` (or `k_fold_merged`), rounded once.
fn k_reference(unpack: KUnpackFn, merge: bool, block_bytes: usize, row: &[u8], xs: &[BlockQ8K]) -> u32 {
    let mut acc = 0.0f64;
    for (blk, x) in row.chunks_exact(block_bytes).zip(xs) {
        let k = unpack(blk);
        let s: i32 = (0..16)
            .map(|j| {
                let dot: i32 = (16 * j..16 * j + 16).map(|i| i32::from(k.u[i]) * i32::from(x.qs[i])).sum();
                i32::from(k.a[j]) * dot
            })
            .sum();
        let m: i32 = (0..16).map(|j| i32::from(k.b[j]) * i32::from(x.bsums[j])).sum();
        acc = if merge { k_fold_merged(acc, k.d, x.d, s + m) } else { k_fold(acc, k.d, k.m, x.d, s, m) };
    }
    (acc as f32).to_bits()
}

/// The q8-layout formats: (format, codes, the AVX2 group).
fn q8_formats() -> [(Fmt, CodesFn, GroupFn<BlockQ8_0>); 4] {
    [
        (Fmt { id: TYPE_Q8_0, repack: repack_q8_0, codes: Some(2..34) }, q8_0_codes, group_q8),
        (Fmt { id: TYPE_Q1_0, repack: repack_q1_0, codes: Some(2..18) }, q1_0_codes, group_q8_small),
        (Fmt { id: TYPE_PQ2_0, repack: repack_pq2_0, codes: Some(2..34) }, pq2_0_codes, group_q8_small),
        (Fmt { id: TYPE_PTQ1_0, repack: repack_ptq1_0, codes: None }, ptq1_0_codes, group_q8_small),
    ]
}

/// `vnni` equals the AVX2 group (activations in ±127) and the scalar reference (every
/// activation pattern up to `edges`) bit for bit, on every q8-layout format.
fn assert_q8_group(name: &str, vnni: GroupFn<BlockQ8_0>, edges: usize, block_counts: &[usize]) {
    for (f, codes, avx2) in q8_formats() {
        let ty = lookup_type(f.id).unwrap();
        let patterns = if f.codes.is_some() { WEIGHT_PATTERNS } else { 1 };
        for p in 0..patterns {
            for &nb in block_counts {
                let (w, packed) = weights(&f, nb, p, 11 + p as u32 * 17 + nb as u32, GROUP_BLOCK_BYTES);
                let per_tok = nb * ty.block_elems / GROUP_ELEMS;
                for e in 0..edges {
                    for n_tok in TOKEN_COUNTS {
                        let (xs, stride) = acts::<BlockQ8_0>(per_tok, n_tok, e, 90 + e as u32 + n_tok as u32);
                        for width in [4, MAX_TILE_TOKENS] {
                            let got = run(vnni, &packed, &xs, stride, n_tok, width);
                            let case = format!("{name} {}: pattern {p}, acts {e}, {nb} blocks, {n_tok} tokens, width {width}", ty.name);
                            if e < QUANT_EDGES {
                                assert_eq!(got, run(avx2, &packed, &xs, stride, n_tok, width), "{case}: vs AVX2 group");
                            }
                            for (t, lanes) in got.iter().enumerate() {
                                for (r, &bits) in lanes.iter().enumerate() {
                                    let row = &w[r * nb * ty.block_bytes..(r + 1) * nb * ty.block_bytes];
                                    let want = q8_reference(f.id, codes, row, &xs[t * stride..t * stride + per_tok]);
                                    assert_eq!(bits, want, "{case}: row {r} token {t} vs reference");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// `vnni` (pair form for `Q4_K` / `Q5_K`, merged for `Q6_K`) equals the AVX2 group and
/// the scalar reference bit for bit, on every activation pattern up to `edges`.
fn assert_k_groups(name: &str, pair: GroupFn<BlockQ8K>, merged: GroupFn<BlockQ8K>, edges: usize, block_counts: &[usize]) {
    let formats: [(Fmt, KUnpackFn, bool, GroupFn<BlockQ8K>, GroupFn<BlockQ8K>); 3] = [
        (Fmt { id: TYPE_Q4_K, repack: repack_q4_k, codes: Some(4..144) }, unpack_q4_k, false, group_k_sum4, pair),
        (Fmt { id: TYPE_Q5_K, repack: repack_q5_k, codes: Some(4..176) }, unpack_q5_k, false, group_k_sum4, pair),
        (Fmt { id: TYPE_Q6_K, repack: repack_q6_k, codes: Some(0..208) }, unpack_q6_k, true, group_k, merged),
    ];
    for (f, unpack, merge, avx2, vnni) in formats {
        let ty = lookup_type(f.id).unwrap();
        for p in 0..WEIGHT_PATTERNS {
            for &nb in block_counts {
                let (w, packed) = weights(&f, nb, p, 23 + p as u32 * 13 + nb as u32, K_GROUP_BYTES);
                for e in 0..edges {
                    for n_tok in TOKEN_COUNTS {
                        let (xs, stride) = acts::<BlockQ8K>(nb, n_tok, e, 70 + e as u32 + n_tok as u32);
                        for width in [4, MAX_TILE_TOKENS] {
                            let got = run(vnni, &packed, &xs, stride, n_tok, width);
                            let case = format!("{name} {}: pattern {p}, acts {e}, {nb} blocks, {n_tok} tokens, width {width}", ty.name);
                            assert_eq!(got, run(avx2, &packed, &xs, stride, n_tok, width), "{case}: vs AVX2 group");
                            for (t, lanes) in got.iter().enumerate() {
                                for (r, &bits) in lanes.iter().enumerate() {
                                    let row = &w[r * nb * ty.block_bytes..(r + 1) * nb * ty.block_bytes];
                                    let want = k_reference(unpack, merge, ty.block_bytes, row, &xs[t * stride..t * stride + nb]);
                                    assert_eq!(bits, want, "{case}: row {r} token {t} vs reference");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn avx_vnni_q8_group_equals_the_avx2_group_and_the_reference_bit_for_bit() {
    if !avx_vnni() {
        skip_note("AVX-VNNI not detected; VNNI q8 group test skipped");
        return;
    }
    assert_q8_group("avxvnni", vex_q8, QUANT_EDGES, &[1, 2, 5, 40]);
}

#[test]
fn avx512_vnni_q8_group_equals_the_avx2_group_and_the_reference_bit_for_bit() {
    if !avx512_vnni() {
        skip_note("AVX-512 VNNI/BW/VL not detected; VNNI q8 group test skipped");
        return;
    }
    assert_q8_group("avx512vnni", zmm_q8, QUANT_EDGES, &[1, 2, 5, 40]);
}

#[test]
fn avx_vnni_k_groups_equal_the_avx2_groups_and_the_reference_bit_for_bit() {
    if !avx_vnni() {
        skip_note("AVX-VNNI not detected; VNNI k group test skipped");
        return;
    }
    assert_k_groups("avxvnni", vex_k_pair, vex_k_merged, QUANT_EDGES, &[1, 2, 3]);
}

#[test]
fn avx512_vnni_k_groups_equal_the_avx2_groups_and_the_reference_bit_for_bit() {
    if !avx512_vnni() {
        skip_note("AVX-512 VNNI/BW/VL not detected; VNNI k group test skipped");
        return;
    }
    assert_k_groups("avx512vnni", evex_k_pair, evex_k_merged, QUANT_EDGES, &[1, 2, 3]);
}

#[test]
fn regression_avx_vnni_q8_group_is_the_exact_dot_on_every_activation_byte() {
    // regression: the offset form must stay the exact `Σ w·y` for −128 activations and
    // −128 codes too (where the AVX2 sign trick wraps), so it never drifts from the
    // reference.
    if !avx_vnni() {
        skip_note("AVX-VNNI not detected; VNNI q8 group test skipped");
        return;
    }
    assert_q8_group("avxvnni", vex_q8, ALL_EDGES, &[3]);
}

#[test]
fn regression_avx512_vnni_q8_group_is_the_exact_dot_on_every_activation_byte() {
    // regression: as above for the zmm step-pair kernel (the halves' exact sum).
    if !avx512_vnni() {
        skip_note("AVX-512 VNNI/BW/VL not detected; VNNI q8 group test skipped");
        return;
    }
    assert_q8_group("avx512vnni", zmm_q8, ALL_EDGES, &[3]);
}

#[test]
fn regression_avx_vnni_k_groups_equal_avx2_on_every_activation_byte() {
    // regression: unsigned K weights need no offset, so −128 activations must give the
    // AVX2 kernel's (also exact) bits.
    if !avx_vnni() {
        skip_note("AVX-VNNI not detected; VNNI k group test skipped");
        return;
    }
    assert_k_groups("avxvnni", vex_k_pair, vex_k_merged, ALL_EDGES, &[2]);
}

#[test]
fn regression_avx512_vnni_k_groups_equal_avx2_on_every_activation_byte() {
    // regression: as above on the EVEX encoding.
    if !avx512_vnni() {
        skip_note("AVX-512 VNNI/BW/VL not detected; VNNI k group test skipped");
        return;
    }
    assert_k_groups("avx512vnni", evex_k_pair, evex_k_merged, ALL_EDGES, &[2]);
}

#[test]
fn regression_q4_k_and_q5_k_repacks_share_each_scale_across_a_32_weight_pair() {
    // regression: the `PAIR` kernels read one scale per 32 weights; they are exact only
    // while the k layout repeats it for both 16-weight halves.
    let lane = |g: &[u8], j: usize, r: usize| {
        let o = K_A + 32 * j + 4 * r;
        i16::from_le_bytes([g[o + 2], g[o + 3]])
    };
    for (id, repack) in [(TYPE_Q4_K, repack_q4_k as RepackFn), (TYPE_Q5_K, repack_q5_k)] {
        for p in 0..WEIGHT_PATTERNS {
            let f = Fmt { id, repack, codes: Some(4..16) };
            let (_, packed) = weights(&f, 3, p, 5 + p as u32, K_GROUP_BYTES);
            for g in packed.chunks_exact(K_GROUP_BYTES) {
                for i in 0..8 {
                    for r in 0..GROUP_ROWS {
                        assert_eq!(lane(g, 2 * i, r), lane(g, 2 * i + 1, r), "type {id} pattern {p} pair {i} row {r}");
                    }
                }
            }
        }
    }
}
