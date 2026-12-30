use super::*;
use bfi_core::{CpuBackend, DType};
use bfi_gguf::{synthetic_blocks, TYPE_Q8_0};

use crate::test_fixtures::pattern;
use crate::test_recording::{NoWindow, Recording};

/// One element read from the table.
fn geglu_one(g: f32, u: f32) -> f32 {
    geglu_with(g, u, |h| gelu_table()[usize::from(h)])
}

#[test]
fn a_sum_in_place_takes_as_many_rows_or_one_for_all() {
    let x = || tutil::f32_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let sum = |y: Vec<f32>| {
        let mut x = x();
        add_in_place(&mut x, &tutil::f32_tensor(vec![y.len()], y)).map(|()| tutil::as_f32(&x).unwrap().to_vec())
    };
    assert_eq!(sum(vec![10.0, 20.0]).unwrap(), [11.0, 22.0, 13.0, 24.0]);
    assert_eq!(sum(vec![10.0, 20.0, 30.0, 40.0]).unwrap(), [11.0, 22.0, 33.0, 44.0]);
    for other in [vec![], vec![1.0], vec![1.0; 3], vec![1.0; 8]] {
        assert!(sum(other).is_err());
    }
}

#[test]
fn geglu_matches_ggml_fp16_table_gelu_and_its_clamps() {
    assert_eq!(geglu_one(0.0, 3.0), 0.0);
    assert_eq!(geglu_one(-10.0, 3.0), 0.0, "≤ -10 is 0");
    assert_eq!(geglu_one(12.0, 0.5), 6.0, "≥ 10 is g · u");
    // inside: both the input and the GELU are rounded to f16
    let g = 0.123_456_7f32;
    let want = f16_to_f32(f32_to_f16(gelu_tanh(f16_to_f32(f32_to_f16(g))))) * 2.0;
    assert_eq!(geglu_one(g, 2.0), want);
    assert!((geglu_one(1.0, 1.0) - 0.841_192).abs() < 1e-3, "tanh GELU(1) ≈ 0.8412");
}

#[test]
fn geglu_is_elementwise_and_checks_shapes() {
    let (g, u) = (tutil::f32_tensor(vec![2, 2], vec![1.0, -1.0, 0.5, 20.0]), tutil::ones_f32(vec![2, 2]));
    let out = geglu(&g, &u).unwrap();
    let want: Vec<f32> = [1.0f32, -1.0, 0.5, 20.0].iter().map(|&x| geglu_one(x, 1.0)).collect();
    assert_eq!(tutil::as_f32(&out).unwrap(), &want[..]);
    assert!(geglu(&g, &tutil::ones_f32(vec![4])).is_err());
}

#[test]
fn scale_multiplies_every_element() {
    let mut x = tutil::f32_tensor(vec![3], vec![1.0, -2.0, 0.5]);
    scale_in_place(&mut x, 4.0).unwrap();
    assert_eq!(tutil::as_f32(&x).unwrap(), &[4.0, -8.0, 2.0]);
}

#[test]
fn queries_that_are_one_chunk_are_read_where_they_are() {
    let q = tutil::f32_tensor(vec![3, 1, 2], pattern(6, 1));
    let in_place = |chunk| {
        let same = std::cell::Cell::new(false);
        let out = by_chunks(&q, 5, chunk, |given, _| {
            same.set(std::ptr::eq(given, &q));
            Ok(Some(given.clone()))
        });
        assert_eq!(tutil::as_f32(&out.unwrap().unwrap()).unwrap(), tutil::as_f32(&q).unwrap());
        same.get()
    };
    assert_eq!([2, 3, 4].map(in_place), [false, true, true]);
}

#[test]
fn split_rows_cuts_f32_and_packed_weights_into_their_row_blocks() {
    let b = CpuBackend;
    let w = tutil::f32_tensor(vec![4, 2], pattern(8, 1));
    let parts = split_rows(&b, &w, &[1, 3]).unwrap();
    assert_eq!((parts[0].shape.clone(), parts[1].shape.clone()), (vec![1, 2], vec![3, 2]));
    assert_eq!(tutil::as_f32(&parts[1]).unwrap(), &tutil::as_f32(&w).unwrap()[2..]);
    assert!(split_rows(&b, &w, &[1, 2]).is_err(), "rows must sum to n_out");

    // Q8_0: 3 rows of 32 = 3 blocks of 34 bytes
    let bytes = synthetic_blocks(TYPE_Q8_0, 3, 5).unwrap();
    let q = b.upload_quant(&[3, 32], DType::Q8_0, &bytes).unwrap();
    let parts = split_rows(&b, &q, &[2, 1]).unwrap();
    let raw = |t: &Tensor| match &t.storage {
        Storage::Quant { bytes, .. } => bytes.clone(),
        Storage::F32(_) | Storage::Interleaved(_) => panic!("stays packed"),
    };
    assert_eq!((raw(&parts[0]), raw(&parts[1])), (bytes[..68].to_vec(), bytes[68..].to_vec()));
    assert_eq!(parts[1].dtype, DType::Q8_0);
}

#[test]
fn regression_split_rows_of_an_interleaved_weight_cuts_its_gguf_rows() {
    // regression: a weight the CPU stores as 16-row groups has no byte range that is a row
    // block; the cuts here fall inside groups and the last group is padded.
    let (b, n_in) = (CpuBackend, 256);
    for (dtype, blocks) in [(DType::Q4_K, 1), (DType::Q6_K, 1), (DType::Q8_0, 8)] {
        let bytes = synthetic_blocks(dtype.ggml_id(), 49 * blocks, 6).unwrap();
        let w = b.upload_quant(&[49, n_in], dtype, &bytes).unwrap();
        if !matches!(w.storage, Storage::Interleaved(_)) {
            bfi_core::skip_test("a type is not stored in groups here");
        }
        let row = bytes.len() / 49;
        let mut at = 0;
        for (part, n) in split_rows(&b, &w, &[20, 3, 26]).unwrap().iter().zip([20, 3, 26]) {
            assert_eq!((part.shape.clone(), part.dtype), (vec![n, n_in], dtype));
            assert_eq!(part.packed_bytes().unwrap(), &bytes[at * row..(at + n) * row], "{dtype:?} rows {at}+{n}");
            at += n;
        }
    }
}

#[test]
fn cache_rows_copies_the_rows_in_the_cache_type() {
    let c = tutil::f32_tensor(vec![4, 1, 2], pattern(8, 2));
    let r = cache_rows(&c, 1, 2).unwrap();
    assert_eq!(r.shape, [2, 1, 2]);
    assert_eq!(tutil::as_f32(&r).unwrap(), &tutil::as_f32(&c).unwrap()[2..6]);
    assert!(cache_rows(&c, 3, 2).is_err());
}

#[test]
fn windowed_attention_is_attention_over_each_rows_last_w_keys() {
    let b = CpuBackend;
    let (n_past, t, w) = (3, 3, 2);
    let k = tutil::f32_tensor(vec![8, 1, 2], pattern(16, 3));
    let v = tutil::f32_tensor(vec![8, 1, 2], pattern(16, 4));
    let q = tutil::f32_tensor(vec![t, 2, 2], pattern(t * 4, 5));
    let got = windowed_attention(&b, &q, &k, &v, n_past, w).unwrap();
    let qs = tutil::as_f32(&q).unwrap();
    for j in 0..t {
        let p = n_past + j;
        let (start, len) = (p + 1 - w, w);
        let qj = tutil::f32_tensor(vec![1, 2, 2], qs[j * 4..(j + 1) * 4].to_vec());
        let ks = cache_rows(&k, start, len).unwrap();
        let vs = cache_rows(&v, start, len).unwrap();
        let want = b.attention(&qj, &ks, &vs, true).unwrap();
        let row = &tutil::as_f32(&got).unwrap()[j * 4..(j + 1) * 4];
        for (a, e) in row.iter().zip(tutil::as_f32(&want).unwrap()) {
            assert!((a - e).abs() < 1e-5, "row {j}: {row:?} vs {want:?}");
        }
    }
}

#[test]
fn a_window_wider_than_the_sequence_is_plain_cached_attention() {
    let b = CpuBackend;
    let k = tutil::f32_tensor(vec![4, 1, 2], pattern(8, 6));
    let v = tutil::f32_tensor(vec![4, 1, 2], pattern(8, 7));
    let q = tutil::f32_tensor(vec![1, 1, 2], pattern(2, 8));
    let got = windowed_attention(&b, &q, &k, &v, 3, 16).unwrap();
    let want = b.attention_cached(&q, &k, &v, 4).unwrap();
    assert_eq!(tutil::as_f32(&got).unwrap(), tutil::as_f32(&want).unwrap());
}

#[test]
fn regression_chunked_windowed_attention_equals_the_per_query_loop_bit_for_bit() {
    // regression: sliding-window attention copied w K/V rows and called attention once
    // per query; it now runs chunks of ≤ w queries over one shared K/V slice with a
    // per-row window mask. Every row must keep its bits (t > 2w: several chunks, the
    // last one short), from a fresh and a continued sequence, on F32 / F16 / Q8_0 caches.
    // w = 20 > 16 queries a chunk: rayon, several units, and F16 / Q8_0 rows dequantized
    // once per call. A backend without windowed attention must give the same bits.
    let b = CpuBackend;
    let plain = NoWindow(Recording::new());
    let (hq, hkv, d) = (4, 2, 32);
    for dtype in [DType::F32, DType::F16, DType::Q8_0] {
        for (w, t, n_past) in [(3, 8, 0), (3, 8, 2), (3, 8, 5), (20, 50, 0), (20, 50, 7)] {
            let cap = n_past + t;
            let cache = |seed| {
                let mut c = b.alloc(&[cap, hkv, d], dtype).unwrap();
                let rows = tutil::f32_tensor(vec![cap, hkv, d], pattern(cap * hkv * d, seed));
                b.kv_store(&mut c, 0, &rows).unwrap();
                c
            };
            let (k, v) = (cache(11), cache(12));
            let q = tutil::f32_tensor(vec![t, hq, d], pattern(t * hq * d, 13));
            let chunked = chunked_attention(&b, &q, &k, &v, n_past, w).unwrap().expect("the CPU backend masks windows");
            let per_query = per_query_attention(&b, &q, &k, &v, n_past, w).unwrap();
            assert_eq!(chunked.shape, per_query.shape, "{dtype:?} w {w} n_past {n_past}");
            let bits = |x: &Tensor| tutil::as_f32(x).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&chunked), bits(&per_query), "{dtype:?} w {w} n_past {n_past}");
            assert_eq!(bits(&windowed_attention(&b, &q, &k, &v, n_past, w).unwrap()), bits(&per_query));
            let fallback = windowed_attention(&plain, &q, &k, &v, n_past, w).unwrap();
            assert_eq!(bits(&fallback), bits(&per_query), "fallback {dtype:?} w {w} n_past {n_past}");
            assert_eq!(plain.0.take(), vec!["attention_cached"; t], "the fallback attends row by row");
        }
    }
}

#[test]
fn regression_every_chunk_carries_the_steps_token_count() {
    // regression: a chunk told the backend only its own size, so the short last chunk of
    // a prefill (10 of 50 queries) was run as a decode, on the other thread pool.
    let rec = Recording::new();
    let (k, v) = (tutil::f32_tensor(vec![50, 1, 2], pattern(100, 6)), tutil::f32_tensor(vec![50, 1, 2], pattern(100, 7)));
    let q = tutil::f32_tensor(vec![50, 1, 2], pattern(100, 8));
    windowed_attention(&rec, &q, &k, &v, 0, 20).unwrap();
    let window = KeyWindow { keys: 20, n_tokens: 50 };
    assert_eq!(rec.take_windows(), [(20, window), (20, window), (10, window)]);
}

#[test]
fn regression_windowed_attention_copies_no_cache_rows() {
    // regression: a decode step copied its window's K and V rows, 2w of them for every
    // windowed layer, before attending. The backend now reads the caches in place; only
    // the row-by-row fallback copies. The bits are the fallback's.
    let copied = || ROWS_COPIED.with(|c| c.get());
    let (hkv, d) = (1, 4);
    for w in [8, 64, 512] {
        let cap = 2 * w;
        let cache = |seed| tutil::f32_tensor(vec![cap, hkv, d], pattern(cap * hkv * d, seed));
        let (k, v) = (cache(21), cache(22));
        let q = tutil::f32_tensor(vec![1, 2, d], pattern(2 * d, 23));
        let before = copied();
        let got = windowed_attention(&CpuBackend, &q, &k, &v, cap - 1, w).unwrap();
        assert_eq!(copied() - before, 0, "w={w}");
        let want = per_query_attention(&CpuBackend, &q, &k, &v, cap - 1, w).unwrap();
        assert_eq!(copied() - before, 2 * w, "w={w}: the fallback copies its window");
        let bits = |x: &Tensor| tutil::as_f32(x).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "w={w}");
    }
}

#[test]
fn regression_geglu_reads_the_gelu_table_and_keeps_every_bit() {
    // regression: every GeGLU element evaluated a tanh, though its input is one of the
    // 65,536 f16 values. The table is computed once; an element is then a lookup.
    let direct = |g: f32| f16_to_f32(f32_to_f16(gelu_tanh(f16_to_f32(f32_to_f16(g)))));
    for bits in 0..=u16::MAX {
        let g = f16_to_f32(bits);
        if g.is_nan() {
            assert!(geglu_one(g, 1.5).is_nan() && direct(g).is_nan(), "a NaN gate stays NaN ({bits:#06x})");
        } else if g > -10.0 && g < 10.0 {
            assert_eq!(geglu_one(g, 1.5).to_bits(), (direct(g) * 1.5).to_bits(), "g={g}");
        }
    }
    let gelus = || GELUS.with(|c| c.get());
    for n in [1024, 4096, 65_536] {
        let (g, u) = (tutil::f32_tensor(vec![1, n], pattern(n, 24)), tutil::f32_tensor(vec![1, n], pattern(n, 25)));
        let before = gelus();
        let out = geglu(&g, &u).unwrap();
        assert_eq!(gelus() - before, 0, "n={n}");
        for ((o, &g), &u) in tutil::as_f32(&out).unwrap().iter().zip(tutil::as_f32(&g).unwrap()).zip(tutil::as_f32(&u).unwrap()) {
            assert_eq!(o.to_bits(), (direct(g) * u).to_bits());
        }
    }
}

#[test]
fn regression_geglu_gives_the_same_bits_direct_from_the_table_and_threaded() {
    // regression: a toy FFN's few elements paid for the whole 65,536-entry table, and a
    // prefill's ran on one thread. Below the table's size, above it and split over the
    // threads (rayon for 64 tokens, the decode team for 8), every element is `geglu_one`,
    // a NaN gate or up value and the clamped ends included.
    let gelus = || GELUS.with(|c| c.get());
    for (t, d) in [(1, 8), (1, 2048), (8, 8192), (64, 2048)] {
        let n = t * d;
        let mut gate: Vec<f32> = pattern(n, 26).iter().map(|v| v * 40.0).collect();
        let mut up = pattern(n, 27);
        (gate[1], gate[n - 1], up[2]) = (f32::NAN, f32::NEG_INFINITY, f32::NAN);
        let want: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| geglu_one(g, u)).collect();
        let before = gelus();
        let out = geglu(&tutil::f32_tensor(vec![t, d], gate), &tutil::f32_tensor(vec![t, d], up)).unwrap();
        assert!(gelus() - before <= if n < MIN_TABLE_ELEMS { n } else { 0 }, "{t} x {d}");
        for (i, (o, w)) in tutil::as_f32(&out).unwrap().iter().zip(&want).enumerate() {
            assert!(o.to_bits() == w.to_bits() || (o.is_nan() && w.is_nan()), "{t} x {d} [{i}]: {o} vs {w}");
        }
        assert!(tutil::as_f32(&out).unwrap()[1].is_nan());
    }
}
