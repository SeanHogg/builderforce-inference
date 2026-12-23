//! Tests of the integer tile kernels, plus the shared "tile vs dequantized reference"
//! check the per-arch modules ([`super::x86`], [`super::neon`]) run on their tables.

use super::act::{quantize_rows, ActBlock, BlockQ8K, BlockQ8_0};
use super::tile::MAX_TILE_TOKENS;
use super::*;
use bfi_gguf::{dequant_tensor, lookup_type, synthetic_blocks, synthetic_floats as floats};

/// One tile kernel's test inputs: `n_tok` tokens of `nb` weight blocks each, quantized
/// with `stride` (one padding block past each token's own).
struct Case<B> {
    row: Vec<u8>,
    /// Each token's f32 activations.
    x: Vec<Vec<f32>>,
    xs: Vec<B>,
    stride: usize,
}

fn case<B: ActBlock>(id: u32, nb: usize, n_tok: usize, seed: u32) -> Case<B> {
    let ty = lookup_type(id).unwrap();
    let n_in = nb * ty.block_elems;
    let row = synthetic_blocks(id, nb, seed).unwrap();
    let per_tok = n_in / B::ELEMS;
    let stride = per_tok + 1;
    let mut xs = vec![B::ZERO; n_tok * stride];
    let x: Vec<Vec<f32>> = (0..n_tok)
        .map(|t| floats(n_in, seed * 31 + t as u32))
        .collect();
    for (t, xt) in x.iter().enumerate() {
        let q = quantize_rows::<B>(xt, 1, n_in);
        xs[t * stride..t * stride + per_tok].copy_from_slice(&q);
    }
    Case { row, x, xs, stride }
}

/// The scalar reference over the dequantized activations, `Σ|w·y|`, and the bound
/// `Σ |w_i| · d_i / 2` on how far 8-bit activations may move the f32 result.
fn reference<B: ActBlock>(id: u32, c: &Case<B>, t: usize) -> (f32, f32, f32) {
    let ty = lookup_type(id).unwrap();
    let per_tok = c.x[t].len() / B::ELEMS;
    let blocks = &c.xs[t * c.stride..t * c.stride + per_tok];
    let y: Vec<f32> = blocks.iter().flat_map(|b| b.dequant()).collect();
    let step: Vec<f32> = blocks
        .iter()
        .flat_map(|b| std::iter::repeat_n(half_step(b), B::ELEMS))
        .collect();
    let vd = ty.vec_dot.unwrap();
    let want: f32 = c
        .row
        .chunks_exact(ty.block_bytes)
        .enumerate()
        .map(|(b, blk)| vd(blk, &y[b * ty.block_elems..(b + 1) * ty.block_elems]))
        .sum();
    let mut w = vec![0.0f32; y.len()];
    dequant_tensor(ty, &c.row, &mut w).unwrap();
    let mag = w.iter().zip(&y).map(|(a, b)| (a * b).abs()).sum();
    let bound = w.iter().zip(&step).map(|(a, h)| a.abs() * h).sum();
    (want, mag, bound)
}

/// Half the quantization step of one activation block (`d / 2`; the block's max maps
/// to ±127, so its dequantized max is `127·d`).
fn half_step<B: ActBlock>(b: &B) -> f32 {
    let amax = b.dequant().iter().fold(0.0f32, |m, x| m.max(x.abs()));
    amax / 127.0 * 0.5
}

fn check<B: ActBlock>(name: &str, id: u32, tile: TileFn<B>, max_tokens: usize) {
    let ty = lookup_type(id).unwrap();
    for (i, nb) in [1usize, 2, 3, 5].into_iter().enumerate() {
        for n_tok in 1..=max_tokens {
            let c = case::<B>(id, nb, n_tok, 7 + i as u32 * 13 + n_tok as u32);
            let mut got = vec![0.0f32; n_tok];
            tile(&c.row, &c.xs, c.stride, &mut got);
            for (t, &g) in got.iter().enumerate() {
                let (want, mag, bound) = reference(id, &c, t);
                assert!(
                    (g - want).abs() <= 1e-5 * mag.max(1.0),
                    "{name} {} blocks={nb} tokens={n_tok} t={t}: {g} vs {want} (|·| {mag})",
                    ty.name
                );
                let exact: f32 = {
                    let mut w = vec![0.0f32; c.x[t].len()];
                    dequant_tensor(ty, &c.row, &mut w).unwrap();
                    w.iter().zip(&c.x[t]).map(|(a, b)| a * b).sum()
                };
                assert!(
                    (g - exact).abs() <= bound + 1e-5 * mag.max(1.0),
                    "{name} {} t={t}: {g} vs f32 {exact} beyond the 8-bit bound {bound}",
                    ty.name
                );
                let mut one = [0.0f32];
                tile(&c.row, &c.xs[t * c.stride..], c.stride, &mut one);
                assert_eq!(
                    one[0].to_bits(),
                    g.to_bits(),
                    "{name} {} blocks={nb}: token {t} of a {n_tok}-tile differs from a 1-tile",
                    ty.name
                );
            }
        }
    }
}

/// A repacked 8-row group against the 1-row tile, row by row and token by token: bit
/// for bit (the batching invariant across the prefill group and decode paths).
fn check_group(name: &str, id: u32, tile: TileFn<BlockQ8_0>, g: GroupDot<BlockQ8_0>) {
    let ty = lookup_type(id).unwrap();
    for nb in [1usize, 3] {
        let n_in = nb * ty.block_elems;
        let w = synthetic_blocks(id, repack::GROUP_ROWS * nb, 40 + nb as u32).unwrap();
        let rows: Vec<&[u8]> = w.chunks_exact(nb * ty.block_bytes).collect();
        let stride = n_in / BlockQ8_0::ELEMS;
        let mut packed = vec![0u8; stride * repack::GROUP_BLOCK_BYTES];
        (g.repack)(&rows, &mut packed);
        for t in 0..3 {
            let x = floats(n_in, 50 + t);
            let xs = quantize_rows::<BlockQ8_0>(&x, 1, n_in);
            let mut lanes = [0.0f32; repack::GROUP_ROWS];
            (g.dot)(&packed, &xs, &mut lanes);
            for (r, row) in rows.iter().enumerate() {
                let mut one = [0.0f32];
                tile(row, &xs, stride, &mut one);
                assert_eq!(
                    lanes[r].to_bits(),
                    one[0].to_bits(),
                    "{name} {} blocks={nb} row {r} token {t}: group {} vs tile {}",
                    ty.name,
                    lanes[r],
                    one[0]
                );
            }
        }
    }
}

/// Every tile of `k` against the registry `vec_dot` over its dequantized activations
/// (float rounding), against the f32 activations (the 8-bit step), and token by token
/// against a 1-token tile (bit for bit), over 1..=`max_tokens` tokens and odd block
/// counts; and every group kernel against its tile ([`check_group`]).
pub(super) fn assert_tiles_match_reference(k: &Kernels) {
    let name = k.level.name();
    for q in k.tiles {
        assert!((1..=MAX_TILE_TOKENS).contains(&q.max_tokens));
        match q.tile {
            QuantTile::Q8K(f) => check::<BlockQ8K>(name, q.type_id, f, q.max_tokens),
            QuantTile::Q8_0(f, g) => {
                check::<BlockQ8_0>(name, q.type_id, f, q.max_tokens);
                check_group(name, q.type_id, f, g);
            }
        }
    }
}

#[test]
fn active_tiles_match_the_references() {
    assert_tiles_match_reference(kernels());
    assert!(
        scalar_kernels().tiles.is_empty(),
        "BFI_SIMD=scalar stays the f32 reference"
    );
}

#[test]
fn native_simd_tables_tile_the_shipped_formats() {
    if matches!(level(), SimdLevel::Avx2Fma | SimdLevel::Neon) {
        for id in [
            bfi_gguf::TYPE_Q4_K,
            bfi_gguf::TYPE_Q6_K,
            bfi_gguf::TYPE_Q8_0,
            bfi_gguf::TYPE_Q1_0,
        ] {
            assert!(
                quant_dot(id).is_some(),
                "type {id} has no tile at {}",
                level().name()
            );
        }
    }
}

#[test]
#[should_panic(expected = "tile shape")]
fn a_short_activation_buffer_is_refused() {
    let Some(q) = kernels().tiles.first() else {
        panic!("tile shape: no tiles at this level");
    };
    let ty = lookup_type(q.type_id).unwrap();
    let row = synthetic_blocks(q.type_id, 2, 1).unwrap();
    let mut out = [0.0f32; 1];
    match q.tile {
        QuantTile::Q8K(f) => f(&row, &[BlockQ8K::ZERO], ty.block_elems / 256, &mut out),
        QuantTile::Q8_0(f, _) => f(&row, &[BlockQ8_0::ZERO], ty.block_elems / 32, &mut out),
    }
}
