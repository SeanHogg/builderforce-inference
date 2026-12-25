//! Tests of `simd::repack`: every repacked row reads back as its dequantized weights.

use super::*;
use bfi_gguf::{
    dequant_tensor, lookup_type, synthetic_blocks, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0, TYPE_Q4_K,
    TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0,
};

fn i16_at(g: &[u8], o: usize) -> i16 {
    i16::from_le_bytes([g[o], g[o + 1]])
}
fn f32_at(g: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(g[o..o + 4].try_into().unwrap())
}
/// Row `r`'s byte `i` of a group's interleaved steps starting at `base`.
fn step_byte(g: &[u8], base: usize, r: usize, i: usize) -> u8 {
    g[base + (i / 4) * GROUP_ROWS * 4 + 4 * r + i % 4]
}

/// Row `r`'s weights back out of a q8-layout buffer: `d · code` per weight.
fn unpack_q8_row(packed: &[u8], r: usize) -> Vec<f32> {
    let mut w = Vec::new();
    for g in packed.chunks_exact(GROUP_BLOCK_BYTES) {
        let d = f32_at(g, 4 * r);
        w.extend((0..GROUP_ELEMS).map(|i| d * step_byte(g, GROUP_ROWS * 4, r, i) as i8 as f32));
    }
    w
}

/// Row `r`'s weights back out of a k-layout buffer: `d·a·u + m·b` per weight.
fn unpack_k_row(packed: &[u8], r: usize) -> Vec<f32> {
    let mut w = Vec::new();
    for g in packed.chunks_exact(K_GROUP_BYTES) {
        let (d, m) = (f32_at(g, K_D + 4 * r), f32_at(g, K_M + 4 * r));
        for i in 0..QK_K {
            let j = i / 16;
            let a = i16_at(g, K_A + j * 4 * GROUP_ROWS + 4 * r);
            assert_eq!(a, i16_at(g, K_A + j * 4 * GROUP_ROWS + 4 * r + 2), "a twice");
            let b = i16_at(g, K_B + (j / 2) * 4 * GROUP_ROWS + 4 * r + 2 * (j % 2));
            let u = step_byte(g, K_Q, r, i);
            w.push(d * a as f32 * u as f32 + m * b as f32);
        }
    }
    w
}

#[test]
fn repacked_rows_hold_the_dequantized_weights() {
    for (id, repack) in [
        (TYPE_Q8_0, repack_q8_0 as RepackFn),
        (TYPE_Q1_0, repack_q1_0),
        (TYPE_PQ2_0, repack_pq2_0),
        (TYPE_PTQ1_0, repack_ptq1_0),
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
            let got = unpack_q8_row(&out, r);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{} row {r} weight {i}", ty.name);
            }
        }
    }
}

#[test]
fn k_layout_rows_hold_the_dequantized_weights() {
    for (id, repack) in [
        (TYPE_Q4_K, repack_q4_k as RepackFn),
        (TYPE_Q5_K, repack_q5_k),
        (TYPE_Q6_K, repack_q6_k),
    ] {
        let ty = lookup_type(id).unwrap();
        let nb = 2;
        let w = synthetic_blocks(id, GROUP_ROWS * nb, 21).unwrap();
        let rows: Vec<&[u8]> = w.chunks_exact(nb * ty.block_bytes).collect();
        let mut out = vec![0u8; nb * K_GROUP_BYTES];
        repack(&rows, &mut out);
        for (r, row) in rows.iter().enumerate() {
            let mut want = vec![0.0f32; nb * QK_K];
            dequant_tensor(ty, row, &mut want).unwrap();
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for (i, (g, w)) in unpack_k_row(&out, r).iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 1e-5 * scale, "{} row {r} weight {i}: {g} vs {w}", ty.name);
            }
        }
    }
}

#[test]
fn the_mm_layout_holds_the_step_layouts_scales_and_codes() {
    // The `smmla` layout only moves bytes: each row's scale and 32 codes per block are
    // the step layout's, at `(4c + r/2) · 16 + (r % 2) · 8` per 8-byte chunk `c`.
    for (id, step_fn, mm_fn) in [
        (TYPE_Q8_0, repack_q8_0 as RepackFn, repack_q8_0_mm as RepackFn),
        (TYPE_Q1_0, repack_q1_0, repack_q1_0_mm),
        (TYPE_PQ2_0, repack_pq2_0, repack_pq2_0_mm),
        (TYPE_PTQ1_0, repack_ptq1_0, repack_ptq1_0_mm),
    ] {
        let ty = lookup_type(id).unwrap();
        let nb = 2;
        let w = synthetic_blocks(id, GROUP_ROWS * nb, 17).unwrap();
        let rows: Vec<&[u8]> = w.chunks_exact(nb * ty.block_bytes).collect();
        let len = nb * ty.block_elems / GROUP_ELEMS * GROUP_BLOCK_BYTES;
        let (mut step, mut mm) = (vec![0u8; len], vec![0u8; len]);
        step_fn(&rows, &mut step);
        mm_fn(&rows, &mut mm);
        for (gs, gm) in step.chunks_exact(GROUP_BLOCK_BYTES).zip(mm.chunks_exact(GROUP_BLOCK_BYTES)) {
            assert_eq!(gs[..GROUP_ROWS * 4], gm[..GROUP_ROWS * 4], "{} scales", ty.name);
            for r in 0..GROUP_ROWS {
                for i in 0..GROUP_ELEMS {
                    let (c, k) = (i / MM_CHUNK, i % MM_CHUNK);
                    let at = GROUP_ROWS * 4 + (c * GROUP_ROWS / 2 + r / 2) * 2 * MM_CHUNK + (r % 2) * MM_CHUNK + k;
                    assert_eq!(gm[at], step_byte(gs, GROUP_ROWS * 4, r, i), "{} row {r} code {i}", ty.name);
                }
            }
        }
    }
}

#[test]
fn the_k_layout_offsets_tile_the_block() {
    assert_eq!(K_A, 64);
    assert_eq!(K_B, K_A + 16 * 32);
    assert_eq!(K_Q, K_B + 8 * 32);
    assert_eq!(K_GROUP_BYTES, K_Q + 64 * 32);
}

#[test]
#[should_panic(expected = "a group is 8 rows")]
fn a_group_is_exactly_eight_rows() {
    let row = [0u8; BLOCK_Q8_0_BYTES];
    repack_q8_0(&[&row[..]; 7], &mut [0u8; GROUP_BLOCK_BYTES]);
}
