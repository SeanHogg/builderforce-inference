//! Timings behind the size constants of the prefill paths, printed by the CPU kernels
//! workflow (`cargo test --release -p bfi-core time_prefill_gmacs -- --ignored --nocapture`):
//! the tokens from which repacking a group pays (each type's `min_tokens`), and an attention
//! unit's fewest rows and key block (`attention_blocks::{MIN_ROWS, KEY_BLOCK}`).

use std::hint::black_box;

use super::attention::Piece;
use super::attention_blocks::{accumulate, score};
use super::qmatmul::matmul_tiled;
use crate::simd::gmacs_tests::{gmacs, seconds};
use crate::simd::prefill::{self, AttnRows};
use crate::simd::{axpy, dot_f32, quant_dot, GroupDot, QuantDot, QuantTile};
use bfi_gguf::{lookup_type, synthetic_blocks, synthetic_floats, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};

/// `q` repacking from `min` tokens on.
fn repacking_from(q: &QuantDot, min: usize) -> QuantDot {
    let tile = match q.tile {
        QuantTile::Q8K(t, g) => QuantTile::Q8K(t, GroupDot { min_tokens: min, ..g }),
        QuantTile::Q8_0(t, g) => QuantTile::Q8_0(t, GroupDot { min_tokens: min, ..g }),
    };
    QuantDot { type_id: q.type_id, tile, max_tokens: q.max_tokens }
}

#[test]
#[ignore]
fn time_prefill_gmacs_by_prompt_tokens() {
    let tokens = [4, 8, 12, 16, 24, 32, 48, 64];
    println!("matmul 1024 rows of 1024, GMAC/s on one thread, repacked groups / 1-row tiles\n| type (repacks from) | {} |", tokens.map(|t| t.to_string()).join(" | "));
    println!("|---|{}", "---|".repeat(tokens.len()));
    let n = 1024;
    for id in [TYPE_Q8_0, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K] {
        let Some(q) = quant_dot(id) else { continue };
        let ty = lookup_type(id).unwrap();
        let w = synthetic_blocks(id, n * n / ty.block_elems, 7).unwrap();
        let from = match &q.tile {
            QuantTile::Q8K(_, g) => g.min_tokens,
            QuantTile::Q8_0(_, g) => g.min_tokens,
        };
        let cells = tokens.map(|t| {
            let x = synthetic_floats(t * n, 8);
            let mut out = vec![0.0f32; t * n];
            let speed = [1, usize::MAX].map(|min| {
                let q = repacking_from(q, min);
                crate::with_sequential(|| gmacs(n * n * t, 3, || matmul_tiled(&q, black_box(&w), black_box(&x), &mut out, (t, n, n, w.len() / n))))
            });
            format!("{:.0} / {:.0}", speed[0], speed[1])
        });
        println!("| {} ({from}) | {} |", ty.name, cells.join(" | "));
    }
}

/// A unit of `rows` queries, each seeing all `keys` keys of one of `HKV` K/V heads.
const HKV: usize = 4;
const D: usize = 128;

/// Nanoseconds per (query, key) of the unit through the several-rows kernels.
fn blocked<const BLOCK: usize>(a: AttnRows, rows: usize, keys: usize) -> f64 {
    let (q, k, w) = unit(rows, keys);
    let seen: Vec<(usize, usize, usize)> = (0..rows).map(|r| (r * D, keys, 0)).collect();
    let (mut out, mut dots) = (vec![0.0f32; rows * D], vec![0.0f32; rows * keys]);
    let s = seconds(20, || {
        score(a, &q, &seen, (&k, 0, HKV, D), false, |r, s, dot| dots[r * keys + s] = dot);
        accumulate::<BLOCK>(a, &mut [Piece { unit: (0, 0, 0), t: 0, r0: 0, out: &mut out }], 0, |r| &w[r * keys..(r + 1) * keys], (&k, 0, HKV, D));
    });
    black_box((&out, &dots));
    s * 1e9 / (rows * keys) as f64
}

/// The same through one `dot_f32` and one `axpy` per pair.
fn per_pair(rows: usize, keys: usize) -> f64 {
    let (q, k, w) = unit(rows, keys);
    let (mut out, mut dots) = (vec![0.0f32; rows * D], vec![0.0f32; rows * keys]);
    let key = |s: usize| &k[s * HKV * D..s * HKV * D + D];
    let s = seconds(20, || {
        for s in 0..keys {
            for r in 0..rows {
                dots[r * keys + s] = dot_f32(key(s), &q[r * D..(r + 1) * D]);
            }
        }
        for s in 0..keys {
            for (r, o) in out.chunks_mut(D).enumerate() {
                axpy(o, w[r * keys + s], key(s));
            }
        }
    });
    black_box((&out, &dots));
    s * 1e9 / (rows * keys) as f64
}

fn unit(rows: usize, keys: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (synthetic_floats(rows * D, 1), synthetic_floats(keys * HKV * D, 2), synthetic_floats(rows * keys, 3))
}

#[test]
#[ignore]
fn time_prefill_gmacs_of_attention_units() {
    let Some(a) = prefill::active().attn else { return };
    println!("attention unit, ns per (query, key) of {D} floats\n| rows | keys | per pair | key block 32 | 64 | 128 | 256 | 512 |\n|---|---|---|---|---|---|---|---|");
    for keys in [128, 512, 2048] {
        for rows in [1, 2, 4, 8, 16, 32] {
            let b = [blocked::<32>(a, rows, keys), blocked::<64>(a, rows, keys), blocked::<128>(a, rows, keys), blocked::<256>(a, rows, keys), blocked::<512>(a, rows, keys)];
            println!("| {rows} | {keys} | {:.1} | {} |", per_pair(rows, keys), b.map(|v| format!("{v:.1}")).join(" | "));
        }
    }
}
