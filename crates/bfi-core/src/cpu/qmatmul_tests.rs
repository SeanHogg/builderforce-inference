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
        for n_tokens in [2, 3, 4, 5, 7, 9, 17, 240] {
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
