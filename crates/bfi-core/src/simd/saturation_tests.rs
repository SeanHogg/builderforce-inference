//! Worst-case integer headroom of every tile and group kernel: blocks whose every
//! weight value is at its format's extreme (`Q4_K` 15, `Q5_K` 31, `Q6_K` 63 with scale
//! −128, `Q8_0` code −128, `Q1_0` +1, `PQ2_0` +2, `PTQ1_0` +1) against activations of all +127, then
//! all −127. A saturating or wrapping i16/i32 sum would show as a result far off the
//! f64 reference, and the group must still equal the tile bit for bit.

use super::act::{quantize_rows, ActBlock, BlockQ8K, BlockQ8_0};
use super::tile::MAX_TILE_TOKENS;
use super::*;
use bfi_gguf::{
    dequant_tensor, f16_to_f32, f32_to_f16, lookup_type, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0, TYPE_Q4_K,
    TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0,
};

/// One block of `id` with every value at its extreme; `None` for a format this check
/// does not build.
fn saturated_block(id: u32) -> Option<Vec<u8>> {
    let ty = lookup_type(id)?;
    let mut b = vec![0xFFu8; ty.block_bytes];
    let d = f32_to_f16(0.0123).to_le_bytes();
    let dmin = f32_to_f16(0.0071).to_le_bytes();
    match id {
        // d, then 32 codes of −128.
        TYPE_Q8_0 => {
            b[..2].copy_from_slice(&d);
            b[2..].fill(0x80);
        }
        // d, then every bit set (+1) / every 2-bit code 3 (+2).
        TYPE_Q1_0 | TYPE_PQ2_0 => b[..2].copy_from_slice(&d),
        // 26 trit bytes of 0xFF (every base-3 digit 2, so +1), then d.
        TYPE_PTQ1_0 => b[26..28].copy_from_slice(&d),
        // d, dmin, 12 scale bytes of 0xFF (every 6-bit scale and min 63), values 15 /
        // 31 (`Q5_K`'s 32 `qh` bytes 0xFF too).
        TYPE_Q4_K | TYPE_Q5_K => {
            b[..2].copy_from_slice(&d);
            b[2..4].copy_from_slice(&dmin);
        }
        // ql, qh all ones (63), 16 scales of −128, then d.
        TYPE_Q6_K => {
            b[192..208].fill(0x80);
            b[208..210].copy_from_slice(&d);
        }
        _ => return None,
    }
    Some(b)
}

/// `n_tok` tokens of `n_in` activations all `v`, quantized.
fn flat<B: ActBlock>(v: f32, n_in: usize, n_tok: usize) -> Vec<B> {
    quantize_rows::<B>(&vec![v; n_tok * n_in], n_tok, n_in)
}

fn check<B: ActBlock>(name: &str, id: u32, tile: TileFn<B>, g: GroupDot<B>, max_tokens: usize) {
    let Some(blk) = saturated_block(id) else { return };
    let ty = lookup_type(id).unwrap();
    let nb = 3;
    let row: Vec<u8> = blk.repeat(nb);
    let n_in = nb * ty.block_elems;
    let mut w = vec![0.0f32; n_in];
    dequant_tensor(ty, &row, &mut w).unwrap();
    let rows: Vec<&[u8]> = vec![row.as_slice(); repack::GROUP_ROWS];
    let stride = n_in / B::ELEMS;
    let mut packed = vec![0u8; stride * g.group_bytes];
    (g.repack)(&rows, &mut packed);
    for v in [1.0f32, -1.0] {
        let n_tok = max_tokens.max(g.max_tokens).min(MAX_TILE_TOKENS);
        let xs = flat::<B>(v, n_in, n_tok);
        let y: Vec<f64> = xs[..stride].iter().flat_map(|b| b.dequant()).map(f64::from).collect();
        let want: f64 = w.iter().zip(&y).map(|(&a, &b)| f64::from(a) * b).sum();
        let mag: f64 = w.iter().zip(&y).map(|(&a, &b)| (f64::from(a) * b).abs()).sum();
        let mut got = vec![0.0f32; max_tokens];
        tile(&row, &xs, stride, &mut got);
        for (t, &g1) in got.iter().enumerate() {
            assert!(
                (f64::from(g1) - want).abs() <= 2e-6 * mag,
                "{name} {} saturated x={v} t={t}: tile {g1} vs f64 {want} (|·| {mag})",
                ty.name
            );
        }
        let mut lanes = vec![[0.0f32; repack::GROUP_ROWS]; g.max_tokens];
        (g.dot)(&packed, &xs, stride, &mut lanes);
        for (t, lane) in lanes.iter().enumerate() {
            let mut one = [0.0f32];
            tile(&row, &xs[t * stride..], stride, &mut one);
            for (r, &l) in lane.iter().enumerate() {
                assert_eq!(
                    l.to_bits(),
                    one[0].to_bits(),
                    "{name} {} saturated x={v} row {r} token {t}: group {l} vs tile {}",
                    ty.name,
                    one[0]
                );
            }
        }
    }
}

/// Every saturated format of `k`'s table, tile against the f64 reference and group
/// against tile.
pub(super) fn assert_saturated_blocks_are_exact(k: &Kernels) {
    let name = k.level.name();
    let mut seen = 0;
    for q in k.tiles {
        seen += usize::from(saturated_block(q.type_id).is_some());
        match q.tile {
            QuantTile::Q8K(f, g) => check::<BlockQ8K>(name, q.type_id, f, g, q.max_tokens),
            QuantTile::Q8_0(f, g) => check::<BlockQ8_0>(name, q.type_id, f, g, q.max_tokens),
        }
    }
    assert!(k.tiles.is_empty() || seen == 7, "{name}: {seen} saturated formats checked");
}

#[test]
fn the_saturated_blocks_are_at_their_extremes() {
    for (id, want) in [
        (TYPE_Q8_0, -128.0f32),
        (TYPE_Q1_0, 1.0),
        (TYPE_PQ2_0, 2.0),
        (TYPE_Q4_K, 15.0 * 63.0 - 63.0 * 0.0071 / 0.0123),
        (TYPE_Q5_K, 31.0 * 63.0 - 63.0 * 0.0071 / 0.0123),
        (TYPE_PTQ1_0, 1.0),
        (TYPE_Q6_K, -128.0 * 31.0),
    ] {
        let ty = lookup_type(id).unwrap();
        let blk = saturated_block(id).unwrap();
        let mut w = vec![0.0f32; ty.block_elems];
        dequant_tensor(ty, &blk, &mut w).unwrap();
        let at = match id {
            TYPE_Q6_K => 208,
            TYPE_PTQ1_0 => 26,
            _ => 0,
        };
        let d = f16_to_f32(u16::from_le_bytes([blk[at], blk[at + 1]]));
        let rel = (w[0] / d - want).abs() / want.abs();
        assert!(rel < 2e-3, "{}: first weight {} = {}·d, want {want}·d", ty.name, w[0], w[0] / d);
        assert!(w.iter().all(|&v| v == w[0]), "{}: every weight equal", ty.name);
    }
}
