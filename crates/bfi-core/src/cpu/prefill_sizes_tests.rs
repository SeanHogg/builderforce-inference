//! Timings behind the size constants of a prefill's attention and KV store, printed by the
//! CPU kernels workflow (`cargo test --release -p bfi-core time_prefill_gmacs -- --ignored
//! --nocapture`): a unit's fewest rows (`simd::prefill::AttnRows::min_rows`) and its key
//! block (`attention_blocks::KEY_BLOCK`), and the tokens a store task takes (`kv::STORE_TOKENS`). The
//! tokens from which repacking a group pays come from `bench/group-thresholds.sh`.

use std::hint::black_box;

use super::attention::Piece;
use super::attention_blocks::{accumulate, score};
use super::attention_panels;
use super::elementwise::softmax_row;
use super::kv::store_by;
use crate::simd::gmacs_tests::seconds;
use crate::simd::prefill::{self, AttnRows};
use crate::simd::{axpy, dot_f32};
use crate::{Backend, CpuBackend, DType, Tensor};
use bfi_gguf::synthetic_floats;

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

/// The same by panels (`attention_panels`), softmax and score scale included, for a head and
/// row count the level has them for.
fn panels(rows: usize, keys: usize) -> f64 {
    let Some(p) = prefill::active().panels.as_ref() else { return f64::NAN };
    let (q, k, _) = unit(rows, keys);
    let seen: Vec<(usize, usize, usize)> = (0..rows).map(|r| (r * D, keys, 0)).collect();
    let mut out = vec![0.0f32; rows * D];
    let s = seconds(20, || {
        attention_panels::attend(p, &mut [Piece { unit: (0, 0, 0), t: 0, r0: 0, out: &mut out }], &q, &seen, (&k, &k), (0, HKV, D), 0.1);
    });
    black_box(&out);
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

/// Nanoseconds per (query, key) of the softmax the other columns leave out.
fn softmax(rows: usize, keys: usize) -> f64 {
    let w = synthetic_floats(rows * keys, 3);
    let mut row = w.clone();
    let s = seconds(20, || {
        row.copy_from_slice(&w);
        row.chunks_exact_mut(keys).for_each(softmax_row);
    });
    black_box(&row);
    s * 1e9 / (rows * keys) as f64
}

fn unit(rows: usize, keys: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (synthetic_floats(rows * D, 1), synthetic_floats(keys * HKV * D, 2), synthetic_floats(rows * keys, 3))
}

#[test]
#[ignore]
fn time_prefill_gmacs_of_attention_units() {
    let Some(a) = prefill::active().attn else { return };
    println!("attention unit, ns per (query, key) of {D} floats\n| rows | keys | per pair | key block 32 | 64 | 128 | 256 | 512 | panels, softmax included | softmax by rows |\n|---|---|---|---|---|---|---|---|---|---|");
    for keys in [128, 512, 2048] {
        for rows in [1, 2, 4, 8, 10, 12, 14, 16, 20, 24, 28, 32] {
            let b = [blocked::<32>(a, rows, keys), blocked::<64>(a, rows, keys), blocked::<128>(a, rows, keys), blocked::<256>(a, rows, keys), blocked::<512>(a, rows, keys)];
            println!("| {rows} | {keys} | {:.1} | {} | {:.1} | {:.1} |", per_pair(rows, keys), b.map(|v| format!("{v:.1}")).join(" | "), panels(rows, keys), softmax(rows, keys));
        }
    }
}

/// A 512-token prompt's K or V of one layer (`HKV` heads of `D`) into its cache, on the pool.
#[test]
#[ignore]
fn time_prefill_gmacs_of_kv_stores() {
    const TOKENS: usize = 512;
    let rows = Tensor::f32(vec![TOKENS, HKV, D], synthetic_floats(TOKENS * HKV * D, 4));
    println!("KV store of {TOKENS} tokens, µs by tokens a task takes\n| cache | 8 | 16 | 32 | 64 | 128 | 512 (one task) |\n|---|---|---|---|---|---|---|");
    for dtype in [DType::F32, DType::F16, DType::Q8_0] {
        let mut cache = CpuBackend.alloc(&[TOKENS, HKV, D], dtype).unwrap();
        let us = [8, 16, 32, 64, 128, TOKENS].map(|n| format!("{:.1}", 1e6 * seconds(200, || store_by(n, &mut cache, 0, black_box(&rows)).unwrap())));
        println!("| {dtype:?} | {} |", us.join(" | "));
    }
}
