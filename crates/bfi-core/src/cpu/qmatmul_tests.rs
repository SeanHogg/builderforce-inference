//! Tests of the integer matmul driver (`super`): task split, token blocks, and the
//! batching invariant on every path (groups, leftover rows, tiles, several token blocks).

use super::*;
use crate::simd::act::effective_activations;
use crate::simd::{quant_dot, scalar_kernels};
use bfi_gguf::{
    dequant_tensor, lookup_type, synthetic_blocks, synthetic_floats, TYPE_PQ2_0, TYPE_PTQ1_0,
    TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0,
};

const TYPES: [u32; 7] = [TYPE_Q8_0, TYPE_Q1_0, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K];

fn run(q: &QuantDot, w: &[u8], x: &[f32], n_tokens: usize, n_out: usize, n_in: usize, row_bytes: usize) -> Vec<f32> {
    let mut out = vec![f32::NAN; n_tokens * n_out];
    matmul_tiled(q, w, x, &mut out, (n_tokens, n_out, n_in, row_bytes));
    out
}

#[test]
fn task_rows_are_whole_groups_and_spread_over_the_threads() {
    assert_eq!(task_rows(1024, 8), 32);
    assert_eq!(task_rows(3072, 8), MAX_TASK_ROWS);
    assert_eq!(task_rows(5, 8), GROUP_ROWS);
    assert_eq!(task_rows(100_000, 1), MAX_TASK_ROWS);
    for (n, t) in [(37, 3), (1000, 16), (8, 0)] {
        let r = task_rows(n, t);
        assert!(r.is_multiple_of(GROUP_ROWS) && (GROUP_ROWS..=MAX_TASK_ROWS).contains(&r), "{n}/{t}: {r}");
    }
}

#[test]
fn token_blocks_are_whole_tiles() {
    assert_eq!(token_block(1168, 4), 112);
    assert_eq!(token_block(TOKEN_BLOCK_BYTES * 2, 4), 4, "at least one tile");
    assert_eq!(token_block(0, 8) % 8, 0);
}

#[test]
#[should_panic(expected = "column write out of bounds")]
fn a_column_write_past_the_row_is_refused() {
    let mut out = vec![0.0f32; 2 * 8];
    Columns::new(&mut out, 8).write(1, 7, &[1.0, 2.0]);
}

#[test]
fn regression_grouped_prefill_equals_single_token_decodes_bit_for_bit() {
    // regression: prefill now repacks whole tasks of rows, blocks the tokens, writes the
    // token-major output directly and uses group kernels for every tiled type (the
    // K-quants, Q5_K and the low-bit formats included); each token's row must still be
    // its own 1-token decode, bit for bit, across tasks, leftover rows and token blocks.
    let (n_out, n_in) = (77, 512);
    for id in TYPES {
        let Some(q) = quant_dot(id) else { continue };
        let ty = lookup_type(id).unwrap();
        let row_bytes = n_in / ty.block_elems * ty.block_bytes;
        let w = synthetic_blocks(id, n_out * n_in / ty.block_elems, 5).unwrap();
        for n_tokens in [2, 3, 4, 5, 7, 9, 17, 97, 240, 243] {
            let x = synthetic_floats(n_tokens * n_in, 6 + n_tokens as u32);
            let all = run(q, &w, &x, n_tokens, n_out, n_in, row_bytes);
            for t in [0, n_tokens / 2, n_tokens - 1] {
                let one = run(q, &w, &x[t * n_in..(t + 1) * n_in], 1, n_out, n_in, row_bytes);
                for (o, (a, b)) in all[t * n_out..(t + 1) * n_out].iter().zip(&one).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{} n={n_tokens} t={t} row {o}: {a} vs {b}", ty.name);
                }
            }
        }
    }
}

#[test]
fn prefill_matches_the_f32_product_of_the_effective_activations() {
    let (n_out, n_in, n_tokens) = (19, 768, 6);
    for id in TYPES {
        let Some(q) = quant_dot(id) else { continue };
        let ty = lookup_type(id).unwrap();
        let row_bytes = n_in / ty.block_elems * ty.block_bytes;
        let w = synthetic_blocks(id, n_out * n_in / ty.block_elems, 8).unwrap();
        let x = synthetic_floats(n_tokens * n_in, 9);
        let got = run(q, &w, &x, n_tokens, n_out, n_in, row_bytes);
        let xe = effective_activations(id, &x, n_in);
        let mut wf = vec![0.0f32; n_out * n_in];
        dequant_tensor(ty, &w, &mut wf).unwrap();
        for t in 0..n_tokens {
            for o in 0..n_out {
                let (wr, xr) = (&wf[o * n_in..(o + 1) * n_in], &xe[t * n_in..(t + 1) * n_in]);
                let want: f32 = wr.iter().zip(xr).map(|(a, b)| a * b).sum();
                let mag: f32 = wr.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                let g = got[t * n_out + o];
                assert!((g - want).abs() <= 1e-4 * mag.max(1.0), "{} t={t} o={o}: {g} vs {want}", ty.name);
            }
        }
    }
    assert!(scalar_kernels().tiles.is_empty());
}

/// The decode path's result for one token: the active 1-token tile per row over that
/// token's own activations (stride `n_in / ELEMS`), as `gemv` runs it.
fn decode<B: ActBlock>(tile: TileFn<B>, w: &[u8], x: &[f32], n_out: usize, n_in: usize, row_bytes: usize) -> Vec<f32> {
    let xs = crate::simd::act::quantize_rows::<B>(x, 1, n_in);
    (0..n_out)
        .map(|o| {
            let mut v = [0.0f32];
            tile(&w[o * row_bytes..(o + 1) * row_bytes], &xs, n_in / B::ELEMS, &mut v);
            v[0]
        })
        .collect()
}

#[test]
fn regression_prefill_equals_the_decode_tile_at_any_thread_count() {
    // regression: the task split depends on the pool's thread count (`task_rows`), and
    // groups vs leftover tiles move with it; every split must give each token the bits
    // of its own decode tile.
    let (n_out, n_in) = (77, 512);
    for id in TYPES {
        let Some(q) = quant_dot(id) else { continue };
        let ty = lookup_type(id).unwrap();
        let row_bytes = n_in / ty.block_elems * ty.block_bytes;
        let w = synthetic_blocks(id, n_out * n_in / ty.block_elems, 11).unwrap();
        // 96+ is past every type's group threshold on every table, 5 below all of them;
        // 97 and 243 leave a group-width tail, and 243 spans token blocks.
        for n_tokens in [5, 96, 97, 243] {
            let x = synthetic_floats(n_tokens * n_in, 12 + n_tokens as u32);
            let pool = run(q, &w, &x, n_tokens, n_out, n_in, row_bytes);
            let alone = crate::par::with_sequential(|| run(q, &w, &x, n_tokens, n_out, n_in, row_bytes));
            assert!(
                pool.iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{} n={n_tokens}: pool and single-thread prefill differ",
                ty.name
            );
            for t in 0..n_tokens {
                let xt = &x[t * n_in..(t + 1) * n_in];
                let want = match q.tile {
                    QuantTile::Q8K(f, _) => decode(f, &w, xt, n_out, n_in, row_bytes),
                    QuantTile::Q8_0(f, _) => decode(f, &w, xt, n_out, n_in, row_bytes),
                };
                for (o, (a, b)) in pool[t * n_out..(t + 1) * n_out].iter().zip(&want).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{} n={n_tokens} t={t} row {o}: {a} vs decode {b}", ty.name);
                }
            }
        }
    }
}

#[test]
fn a_task_repack_stays_within_the_pack_budget() {
    assert_eq!(pack_rows(64, 11_520), 64, "n_in 1024 Q4_K: 64 rows fit");
    let wide = 32 * 2880; // n_in 8192 Q4_K: 92 KB per 8-row group
    let r = pack_rows(64, wide);
    assert!(r.is_multiple_of(GROUP_ROWS) && r / GROUP_ROWS * wide <= MAX_PACK_BYTES, "{r}");
    assert_eq!(pack_rows(64, MAX_PACK_BYTES * 4), GROUP_ROWS, "at least one group");
}

#[test]
fn regression_a_wide_task_stays_within_the_pack_budget_after_rounding() {
    // regression: a task's rows were cut to the budget in 8-row groups and then rounded UP
    // to 16-row ones, past it.
    for per_group in [11_520, 40_000, 32 * 2880, 100_000, MAX_PACK_BYTES / 2] {
        for rows in [GROUP_ROWS, 24, MAX_TASK_ROWS] {
            let r = packed_task_rows(rows, [per_group, 9_216].into_iter(), true);
            assert!(r.is_multiple_of(WIDE_ROWS) && r > 0, "{per_group}: {r}");
            assert!(r / GROUP_ROWS * per_group <= MAX_PACK_BYTES, "{per_group} B per 8 rows: {r} rows");
        }
    }
    // n_in 12288 Q4_K: one 16-row group alone is 277 KB, and a task holds at least one.
    assert_eq!(packed_task_rows(64, [48 * 2880].into_iter(), true), WIDE_ROWS);
    assert_eq!(packed_task_rows(64, [48 * 2880].into_iter(), false), GROUP_ROWS);
}

#[test]
fn regression_a_prefill_keeps_its_bits_with_and_without_the_row_order_activations() {
    // regression: a call whose rows all go through 16-row groups quantizes its tokens
    // straight into the panels; one with rows left over keeps the row-order blocks too.
    // Each token must be its own 1-token decode either way.
    let (n_in, n_tokens) = (512, 99);
    let x = synthetic_floats(n_tokens * n_in, 21);
    for id in TYPES {
        let Some(q) = quant_dot(id) else { continue };
        let ty = lookup_type(id).unwrap();
        let row_bytes = n_in / ty.block_elems * ty.block_bytes;
        for n_out in [15, 16, 40, 64] {
            let w = synthetic_blocks(id, n_out * n_in / ty.block_elems, 22).unwrap();
            let all = run(q, &w, &x, n_tokens, n_out, n_in, row_bytes);
            for t in [0, 7, 8, n_tokens - 1] {
                let one = run(q, &w, &x[t * n_in..(t + 1) * n_in], 1, n_out, n_in, row_bytes);
                let same = all[t * n_out..(t + 1) * n_out].iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{} n_out={n_out} token {t}", ty.name);
            }
        }
    }
}

#[test]
fn regression_spec_decode_verify_batches_stay_on_the_tiles() {
    // regression: group thresholds of 3-5 tokens made spec-decode verify batches and
    // small chunked prefills repack a group per task; measured, the tiles win there.
    for id in TYPES {
        let Some(q) = quant_dot(id) else { continue };
        let min = match &q.tile {
            QuantTile::Q8K(_, g) => g.min_tokens,
            QuantTile::Q8_0(_, g) => g.min_tokens,
        };
        assert!(min > 8, "{}: group threshold {min}", lookup_type(id).unwrap().name);
    }
}

#[test]
fn columns_of_some_rows_hold_those_rows_alone() {
    let mut out = [0.0f32; 2 * 3];
    let cols = Columns::of_rows(&mut out, 8..11);
    cols.write(1, 9, &[1.0, 2.0]);
    cols.update(2, 8..9, |at, y| y + at as f32 + 5.0);
    assert_eq!(out, [5.0, 0.0, 0.0, 8.0, 1.0, 2.0]);
}

#[test]
#[should_panic(expected = "column write out of bounds")]
fn columns_of_some_rows_refuse_the_row_before_them() {
    Columns::of_rows(&mut [0.0f32; 6], 8..11).write(0, 7, &[1.0]);
}

#[test]
fn regression_a_fused_calls_second_products_take_one_tasks_rows() {
    // regression: swiglu's `up` products had a buffer of the whole output's size: 20 MB for 512
    // tokens of a 4B model, past what `scratch` keeps, so every layer took new pages for it.
    let (n_tokens, n_out, n_in) = (40, 40 * MAX_TASK_ROWS, 256);
    let w = synthetic_blocks(TYPE_Q4_K, n_out, 31).unwrap();
    let q = quant_dot(TYPE_Q4_K);
    let Some(q) = q else { return crate::skip_test("no Q4_K integer kernel at this SIMD level") };
    let weight = || Weight { q, rows: WeightRows::Gguf(&w, w.len() / n_out) };
    let x = synthetic_floats(n_tokens * n_in, 32);
    let mut out = vec![f32::NAN; n_tokens * n_out];
    let kept = crate::par::with_sequential(|| {
        SECOND.with(Cell::take);
        assert!(matmul_tiled_fused(&[weight(), weight()], &x, &mut out, (n_tokens, n_out, n_in), Epilogue::SwiGlu));
        SECOND.with(Cell::take).capacity()
    });
    assert!((1..=2 * n_tokens * MAX_TASK_ROWS).contains(&kept), "{kept} values kept");
    assert!(out.iter().all(|v| v.is_finite()));
}
