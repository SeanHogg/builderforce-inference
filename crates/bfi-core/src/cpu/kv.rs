//! The CPU KV cache: `[cap, hkv, d]` per layer in F32, F16 or `Q8_0` (each
//! (position, head) row of `d` values packed on its own), written by
//! `Backend::kv_store` and read in place by `Backend::attention_cached`.
//!
//! A row is converted the same way alone or in a batch, so a prefill of `n` tokens
//! stores the same bytes as `n` decodes. F32 is lossless; F16 halves and `Q8_0` (the ggml
//! `block_q8_0` layout: an f16 scale and 32 `i8`) quarters the cache's memory traffic,
//! at the precision of those formats. A `Q8_0` row is quantized by the activation
//! quantizer (`simd::act`), so the cache and the matmul activations share one rounding
//! and one non-finite policy (a block holding NaN / ±inf reads back as NaN).

use anyhow::{bail, ensure};
use bfi_gguf::{f32_to_f16, GgmlType, BLOCK_Q8_0_BYTES, QK8_0, TYPE_F16, TYPE_Q8_0};

use super::attention::{attend_window, Values};
use super::gemv::Kernel;
use super::{ggml_ty, tokens};
use crate::backend::KeyWindow;
use crate::compose::kv_dims;
use crate::simd::act::{ActBlock, BlockQ8_0};
use crate::par;
use crate::tensor::{Storage, Tensor};

/// One (position, head) row of F32 into the cache format.
type PackRow = fn(&[f32], &mut [u8]);

/// Tokens of rows one task stores: a decode step is one task, a prefill's are split over
/// the pool (an untouched cache page is also zeroed by the thread that first writes it).
/// `super::prefill_sizes_tests` times it against other sizes; the numbers are in
/// `docs/bench/cpu-prefill-kernels-2026-12-25.md`.
const STORE_TOKENS: usize = 32;

/// Store F32 `rows` into `cache` at row `offset`, in the cache's dtype.
pub(super) fn store(cache: &mut Tensor, offset: usize, rows: &Tensor) -> anyhow::Result<()> {
    store_by(STORE_TOKENS, cache, offset, rows)
}

/// [`store`] in tasks of `per_task` tokens.
pub(super) fn store_by(per_task: usize, cache: &mut Tensor, offset: usize, rows: &Tensor) -> anyhow::Result<()> {
    let (t, h, d) = kv_dims(cache, offset, rows)?;
    let (pack, out_row): (PackRow, usize) = match &cache.storage {
        Storage::F32(_) => {
            let row = h * d;
            let src = &rows.as_f32()?[..t * row];
            let dst = &mut cache.as_f32_mut()?[offset * row..(offset + t) * row];
            par::for_each_chunk_indexed(par::Pool::for_tokens(tokens(rows)), dst, per_task * row, |c, out| {
                // A row at a time: one copy of a whole task's rows took 8 times as long (208
                // against 25 µs a prompt) in one of two builds of the same loop on EPYC 7763
                // (run 51760037397).
                for (x, out) in src[c * per_task * row..].chunks_exact(d).zip(out.chunks_exact_mut(d)) {
                    out.copy_from_slice(x);
                }
            });
            return Ok(());
        }
        Storage::Quant { ggml_id: TYPE_F16, .. } => (pack_f16, 2 * d),
        Storage::Quant { ggml_id: TYPE_Q8_0, .. } if d.is_multiple_of(QK8_0) => (pack_q8_0, d / QK8_0 * BLOCK_Q8_0_BYTES),
        _ => bail!("kv_store: unsupported KV cache {:?} (head dim {d})", cache.dtype),
    };
    let src = rows.as_f32()?;
    let Storage::Quant { bytes, .. } = &mut cache.storage else { unreachable!("matched above") };
    let dst = &mut bytes[offset * h * out_row..(offset + t) * h * out_row];
    par::for_each_chunk_indexed(par::Pool::for_tokens(tokens(rows)), dst, per_task * h * out_row, |c, out| {
        for (x, out) in src[c * per_task * h * d..].chunks_exact(d).zip(out.chunks_exact_mut(out_row)) {
            pack(x, out);
        }
    });
    Ok(())
}

/// Attention of `q` over the first `n_kv` rows of the caches `k` / `v`, in place.
pub(super) fn attention(q: &Tensor, k: &Tensor, v: &Tensor, n_kv: usize) -> anyhow::Result<Tensor> {
    attention_windowed(q, k, v, n_kv, None)
}

/// [`attention`], each query row also limited to the last `window.keys` keys up to its
/// own position (`super::attention::attend_window`).
pub(super) fn attention_windowed(q: &Tensor, k: &Tensor, v: &Tensor, n_kv: usize, window: Option<KeyWindow>) -> anyhow::Result<Tensor> {
    let (tq, hq, d) = super::parse_bth(q, "attention q")?;
    let (ks, vs) = (k.shape.as_slice(), v.shape.as_slice());
    ensure!(ks.len() == 3 && ks == vs, "attention_cached: K {ks:?} / V {vs:?} caches differ or are not rank-3");
    let (cap, hkv) = (ks[0], ks[1]);
    ensure!(ks[2] == d, "attention_cached: head dim {} != q's {d}", ks[2]);
    ensure!(n_kv <= cap && tq <= n_kv, "attention_cached: {tq} queries over {n_kv} of {cap} rows");
    ensure!(hkv > 0 && hq.is_multiple_of(hkv), "attention_cached: hq {hq} % hkv {hkv} != 0");
    // No query sees a key before the first query's window: the rows read start there.
    let first = window.map_or(0, |w| w.first_key(n_kv - tq)).min(n_kv - tq);
    let (from, to) = (first * hkv, n_kv * hkv);
    let keys = match &k.storage {
        Storage::F32(data) => Kernel::F32(&data[from * d..to * d], d),
        Storage::Quant { ggml_id, bytes, .. } => match Kernel::packed(*ggml_id, &bytes[from * row_bytes(ggml_ty(*ggml_id)?, d)..], d)? {
            Some(kernel) => kernel,
            None => bail!("attention_cached: head dim {d} is not whole {:?} blocks", k.dtype),
        },
        Storage::Interleaved(_) => bail!("attention_cached: an interleaved weight is not a KV cache"),
    };
    let values = match &v.storage {
        Storage::F32(data) => Values::F32(&data[from * d..to * d]),
        Storage::Quant { ggml_id, bytes, .. } => {
            let ty = ggml_ty(*ggml_id)?;
            ensure!(d.is_multiple_of(ty.block_elems), "attention_cached: V head dim {d} is not whole {:?} blocks", v.dtype);
            let row_bytes = row_bytes(ty, d);
            Values::Packed { ty, bytes: &bytes[from * row_bytes..], row_bytes }
        }
        Storage::Interleaved(_) => bail!("attention_cached: an interleaved weight is not a KV cache"),
    };
    let out = attend_window(q.as_f32()?, keys, values, (tq, hq, d), (n_kv - first, hkv), true, window);
    Ok(Tensor::f32(vec![tq, hq, d], out))
}

/// Bytes of one (position, head) row of `d` values, whole blocks of `ty`.
fn row_bytes(ty: &GgmlType, d: usize) -> usize {
    d / ty.block_elems * ty.block_bytes
}

fn pack_f16(x: &[f32], out: &mut [u8]) {
    for (v, o) in x.iter().zip(out.chunks_exact_mut(2)) {
        o.copy_from_slice(&f32_to_f16(*v).to_le_bytes());
    }
}

/// Rows in the ggml `block_q8_0` layout: each 32 values quantized by
/// [`BlockQ8_0::quantize`] (the activation quantizer, which rounds like ggml's AVX
/// `quantize_row_q8_0` path, not its `_ref`: `x · (127 / amax)` rounded to nearest, ties
/// to even), the scale stored as f16.
fn pack_q8_0(x: &[f32], out: &mut [u8]) {
    for (xs, o) in x.chunks_exact(BlockQ8_0::ELEMS).zip(out.chunks_exact_mut(BLOCK_Q8_0_BYTES)) {
        let b = BlockQ8_0::quantize(xs);
        o[..2].copy_from_slice(&f32_to_f16(b.d).to_le_bytes());
        for (q, v) in o[2..].iter_mut().zip(b.qs) {
            *q = v as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Backend, CpuBackend, DType};
    use bfi_gguf::{lookup_type, synthetic_floats};

    /// A tensor's storage as bytes (F32 by bit pattern).
    fn raw(t: &Tensor) -> Vec<u8> {
        match &t.storage {
            Storage::F32(v) => v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect(),
            Storage::Quant { bytes, .. } => bytes.clone(),
            Storage::Interleaved(_) => panic!("a cache is never interleaved"),
        }
    }

    fn cache(dtype: DType, cap: usize, h: usize, d: usize) -> Tensor {
        CpuBackend.alloc(&[cap, h, d], dtype).unwrap()
    }

    #[test]
    fn q8_0_and_f16_rows_round_trip_within_their_precision() {
        let (h, d) = (2, 64);
        let rows = Tensor::f32(vec![3, h, d], synthetic_floats(3 * h * d, 5));
        for (dtype, tol) in [(DType::F16, 1e-3f32), (DType::Q8_0, 1.0 / 127.0)] {
            let mut c = cache(dtype, 4, h, d);
            store(&mut c, 1, &rows).unwrap();
            let all = CpuBackend.dequant(&c).unwrap();
            let got = &all.as_f32().unwrap()[h * d..4 * h * d];
            for (row_g, row_x) in got.chunks(32).zip(rows.as_f32().unwrap().chunks(32)) {
                let amax = row_x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                for (g, x) in row_g.iter().zip(row_x) {
                    assert!((g - x).abs() <= tol * amax.max(1e-6) + 1e-6, "{dtype:?}: {g} vs {x}");
                }
            }
            assert!(all.as_f32().unwrap()[..h * d].iter().all(|&v| v == 0.0), "row 0 untouched");
        }
    }

    #[test]
    fn a_batch_stores_the_same_bytes_as_one_row_at_a_time() {
        let (h, d, t) = (2, 32, 5);
        let xs = synthetic_floats(t * h * d, 7);
        for dtype in [DType::F32, DType::F16, DType::Q8_0] {
            let mut batch = cache(dtype, t, h, d);
            store(&mut batch, 0, &Tensor::f32(vec![t, h, d], xs.clone())).unwrap();
            let mut single = cache(dtype, t, h, d);
            for i in 0..t {
                let row = Tensor::f32(vec![1, h, d], xs[i * h * d..(i + 1) * h * d].to_vec());
                store(&mut single, i, &row).unwrap();
            }
            assert_eq!(raw(&batch), raw(&single), "{dtype:?}");
        }
    }

    #[test]
    fn regression_a_long_batch_split_over_tasks_stores_each_row_in_place() {
        // regression: one thread stored a prefill's rows; more tokens than one task holds
        // must land where a row at a time puts them, after an offset, in every format.
        let (h, d, t, at) = (2, 32, 2 * STORE_TOKENS + 5, 3);
        let xs = synthetic_floats(t * h * d, 8);
        for dtype in [DType::F32, DType::F16, DType::Q8_0] {
            let (mut batch, mut single) = (cache(dtype, at + t + 1, h, d), cache(dtype, at + t + 1, h, d));
            store(&mut batch, at, &Tensor::f32(vec![t, h, d], xs.clone())).unwrap();
            for (i, row) in xs.chunks(h * d).enumerate() {
                store(&mut single, at + i, &Tensor::f32(vec![1, h, d], row.to_vec())).unwrap();
            }
            assert_eq!(raw(&batch), raw(&single), "{dtype:?}");
        }
    }

    #[test]
    fn f32_cache_attention_equals_attention_over_the_copied_prefix_bit_for_bit() {
        // regression: the model copied the cache prefix and called `attention`; reading
        // the cache in place must give the same bits.
        let (cap, hkv, hq, d, n) = (8, 2, 4, 16, 6);
        let mut k = cache(DType::F32, cap, hkv, d);
        let mut v = cache(DType::F32, cap, hkv, d);
        let ks = Tensor::f32(vec![n, hkv, d], synthetic_floats(n * hkv * d, 1));
        let vs = Tensor::f32(vec![n, hkv, d], synthetic_floats(n * hkv * d, 2));
        store(&mut k, 0, &ks).unwrap();
        store(&mut v, 0, &vs).unwrap();
        for tq in [1, 3, n] {
            let q = Tensor::f32(vec![tq, hq, d], synthetic_floats(tq * hq * d, 3));
            let got = attention(&q, &k, &v, n).unwrap();
            let want = CpuBackend.attention(&q, &ks, &vs, true).unwrap();
            assert_eq!(raw(&got), raw(&want), "tq={tq}");
        }
    }

    #[test]
    fn regression_windowed_attention_reads_a_long_cache_from_its_first_window() {
        // regression: the model copied the window's K/V rows out of the cache for every
        // step; the whole cache is now attended in place. Its rows before the first
        // query's window (NaN here) must not reach the output: the bits are those of a
        // cache that holds the window's rows alone, however far into the sequence it
        // starts. This checks the values only: a masked key weighs 0 even when it is
        // scored, so it does not show the rows go unread
        // (`regression_a_windowed_unit_scores_no_key_before_its_first_window` counts).
        let (hkv, hq, d, w) = (2, 4, 32, 5);
        for dtype in [DType::F32, DType::F16, DType::Q8_0] {
            for (n_kv, tq) in [(9, 1), (40, 3), (200, w)] {
                let len = w + tq - 1;
                let (mut pair, mut alone) = (Vec::new(), Vec::new());
                for seed in [21, 22] {
                    let rows = Tensor::f32(vec![len, hkv, d], synthetic_floats(len * hkv * d, seed));
                    let unread = Tensor::f32(vec![n_kv - len, hkv, d], vec![f32::NAN; (n_kv - len) * hkv * d]);
                    let (mut long, mut short) = (cache(dtype, n_kv + 1, hkv, d), cache(dtype, len, hkv, d));
                    store(&mut long, 0, &unread).unwrap();
                    store(&mut long, n_kv - len, &rows).unwrap();
                    store(&mut short, 0, &rows).unwrap();
                    pair.push(long);
                    alone.push(short);
                }
                let q = Tensor::f32(vec![tq, hq, d], synthetic_floats(tq * hq * d, 23));
                let window = Some(KeyWindow { keys: w, n_tokens: tq });
                let got = attention_windowed(&q, &pair[0], &pair[1], n_kv, window).unwrap();
                let want = attention_windowed(&q, &alone[0], &alone[1], len, window).unwrap();
                assert!(want.as_f32().unwrap().iter().all(|x| x.is_finite()));
                assert_eq!(raw(&got), raw(&want), "{dtype:?} n_kv={n_kv} tq={tq}");
            }
        }
    }

    #[test]
    fn quantized_cache_attention_stays_close_to_f32() {
        let (cap, hkv, hq, d, n) = (16, 2, 4, 64, 12);
        let ks = Tensor::f32(vec![n, hkv, d], synthetic_floats(n * hkv * d, 11));
        let vs = Tensor::f32(vec![n, hkv, d], synthetic_floats(n * hkv * d, 12));
        let q = Tensor::f32(vec![1, hq, d], synthetic_floats(hq * d, 13));
        let want = CpuBackend.attention(&q, &ks, &vs, true).unwrap();
        for dtype in [DType::F16, DType::Q8_0] {
            let (mut k, mut v) = (cache(dtype, cap, hkv, d), cache(dtype, cap, hkv, d));
            store(&mut k, 0, &ks).unwrap();
            store(&mut v, 0, &vs).unwrap();
            let got = attention(&q, &k, &v, n).unwrap();
            for (g, w) in got.as_f32().unwrap().iter().zip(want.as_f32().unwrap()) {
                assert!((g - w).abs() < 0.03, "{dtype:?}: {g} vs {w}");
            }
        }
        assert!(lookup_type(TYPE_Q8_0).is_some());
    }

    #[test]
    fn a_packed_row_is_in_the_ggml_block_q8_0_layout() {
        // The layout (f16 scale, 32 i8) that ggml's dequantizer reads back; the rounding
        // is the activation quantizer's (ggml's AVX path, not `quantize_row_q8_0_ref`).
        let x: Vec<f32> = (0..32).map(|i| i as f32 - 16.0).collect();
        let mut out = [0u8; BLOCK_Q8_0_BYTES];
        pack_q8_0(&x, &mut out);
        let mut back = [0.0f32; 32];
        (lookup_type(TYPE_Q8_0).unwrap().dequant_row)(&out, &mut back);
        assert_eq!(out[2] as i8, -127, "the largest magnitude maps to ±127");
        for (b, v) in back.iter().zip(&x) {
            assert!((b - v).abs() <= 16.0 / 127.0, "{b} vs {v}");
        }
    }

    #[test]
    fn a_rewound_cache_overwritten_at_an_offset_equals_one_written_fresh() {
        // A rejected draft rewinds the sequence and the next forward overwrites the rows
        // past it: the cache must then hold exactly what a fresh write would.
        let (h, d) = (2, 64);
        let a = Tensor::f32(vec![5, h, d], synthetic_floats(5 * h * d, 11));
        let b = Tensor::f32(vec![2, h, d], synthetic_floats(2 * h * d, 12));
        let fresh_rows = {
            let (av, bv) = (a.as_f32().unwrap(), b.as_f32().unwrap());
            let mut v = av[..3 * h * d].to_vec();
            v.extend_from_slice(bv);
            Tensor::f32(vec![5, h, d], v)
        };
        let q = Tensor::f32(vec![1, 4, d], synthetic_floats(4 * d, 13));
        for dtype in [DType::F32, DType::F16, DType::Q8_0] {
            let (mut kc, mut vc) = (cache(dtype, 8, h, d), cache(dtype, 8, h, d));
            store(&mut kc, 0, &a).unwrap();
            store(&mut vc, 0, &a).unwrap();
            store(&mut kc, 3, &b).unwrap();
            store(&mut vc, 3, &b).unwrap();
            let (mut kf, mut vf) = (cache(dtype, 8, h, d), cache(dtype, 8, h, d));
            store(&mut kf, 0, &fresh_rows).unwrap();
            store(&mut vf, 0, &fresh_rows).unwrap();
            let row = raw(&kc).len() / 8;
            assert_eq!(raw(&kc)[..5 * row], raw(&kf)[..5 * row], "{dtype:?}: K rows");
            let got = attention(&q, &kc, &vc, 5).unwrap();
            let want = attention(&q, &kf, &vf, 5).unwrap();
            let bits = |t: &Tensor| t.as_f32().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "{dtype:?}: attention after the rewind");
        }
    }

    #[test]
    fn a_non_finite_q8_0_block_reads_back_as_nan_like_the_activation_quantizer() {
        let mut x: Vec<f32> = (0..32).map(|i| i as f32).collect();
        x[3] = f32::NAN;
        let mut out = [0u8; BLOCK_Q8_0_BYTES];
        pack_q8_0(&x, &mut out);
        let mut back = [0.0f32; 32];
        (lookup_type(TYPE_Q8_0).unwrap().dequant_row)(&out, &mut back);
        assert!(back.iter().all(|v| v.is_nan()), "the NaN propagates, as on the matmul activation path");
    }
}

#[cfg(test)]
mod timing {
    use super::*;
    use crate::{Backend, CpuBackend, DType};

    #[test]
    #[ignore]
    fn time_decode_attention() {
        // Qwen3-4B's shape: 32 query heads over 8 K/V heads of 128; tq = 1 is a decode,
        // 2..=8 a spec-decode verify. BFI_ATT_N / BFI_ATT_DT / BFI_ATT_TQ (comma lists)
        // pick the cells, BFI_ATT_HKV another number of K/V heads; each sample runs ~50 ms worth of calls.
        let list = |key: &str, all: &str| -> Vec<String> {
            std::env::var(key).unwrap_or_else(|_| all.to_string()).split(',').map(str::to_string).collect()
        };
        let hkv: usize = list("BFI_ATT_HKV", "8")[0].parse().unwrap();
        let dtypes = [("F32", DType::F32), ("F16", DType::F16), ("Q8_0", DType::Q8_0)];
        for n in list("BFI_ATT_N", "70,512,4096").iter().map(|x| x.parse::<usize>().unwrap()) {
            for name in list("BFI_ATT_DT", "F32,F16,Q8_0") {
                let dtype = dtypes.iter().find(|d| d.0 == name).expect("F32, F16 or Q8_0").1;
                let mut k = CpuBackend.alloc(&[n, hkv, 128], dtype).unwrap();
                let mut v = CpuBackend.alloc(&[n, hkv, 128], dtype).unwrap();
                let rows = Tensor::f32(vec![n, hkv, 128], bfi_gguf::synthetic_floats(n * hkv * 128, 1));
                store(&mut k, 0, &rows).unwrap();
                store(&mut v, 0, &rows).unwrap();
                for tq in list("BFI_ATT_TQ", "1,2,5,8").iter().map(|x| x.parse::<usize>().unwrap()) {
                    let q = Tensor::f32(vec![tq, 32, 128], bfi_gguf::synthetic_floats(tq * 32 * 128, 2));
                    let t0 = std::time::Instant::now();
                    std::hint::black_box(attention(&q, &k, &v, n).unwrap());
                    let reps = (50_000.0 / (t0.elapsed().as_secs_f64() * 1e6).max(1.0)).clamp(3.0, 2000.0) as usize;
                    let mut times: Vec<f64> = (0..5)
                        .map(|_| {
                            let t0 = std::time::Instant::now();
                            for _ in 0..reps {
                                std::hint::black_box(attention(&q, &k, &v, n).unwrap());
                            }
                            t0.elapsed().as_secs_f64() * 1e6 / reps as f64
                        })
                        .collect();
                    times.sort_by(f64::total_cmp);
                    eprintln!("n={n} hkv={hkv} {dtype:?} tq={tq}: median {:.1} us", times[2]);
                }
            }
        }
    }
}
