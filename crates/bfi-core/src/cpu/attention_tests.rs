//! Tests of [`super`]: the bits of every unit plan against the former per-head loop.

use super::*;
use bfi_gguf::synthetic_floats;

use crate::cpu::kv;
use crate::par::on_threads;
use crate::{Backend, CpuBackend, DType, Tensor};

/// The former single-threaded copy-then-attend loop, verbatim: the reference the
/// generic row path must equal bit for bit on F32 K/V.
fn reference(q: &[f32], k: &[f32], v: &[f32], (tq, hq, d): (usize, usize, usize), (tk, hkv): (usize, usize)) -> Vec<f32> {
    let reps = hq / hkv;
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0.0f32; tq * hq * d];
    for i in 0..tq * hq {
        let (t, h) = (i / hq, i % hq);
        let hkv_i = h / reps;
        let qv = &q[(t * hq + h) * d..(t * hq + h) * d + d];
        let qpos = if tq == tk { t } else { tk.saturating_sub(tq) + t };
        let mut scores = vec![0.0f32; tk];
        let mut max = f32::NEG_INFINITY;
        for s in 0..tk {
            if s > qpos {
                scores[s] = f32::NEG_INFINITY;
                continue;
            }
            let kv = &k[(s * hkv + hkv_i) * d..(s * hkv + hkv_i) * d + d];
            scores[s] = simd::dot_f32(qv, kv) * scale;
            max = max.max(scores[s]);
        }
        let mut sum = 0.0f32;
        for sc in scores.iter_mut() {
            if sc.is_finite() {
                *sc = simd::expf::exp(*sc - max);
                sum += *sc;
            } else {
                *sc = 0.0;
            }
        }
        for sc in scores.iter_mut() {
            *sc /= sum;
        }
        let ov = &mut out[i * d..(i + 1) * d];
        for (s, &w) in scores.iter().enumerate() {
            if w != 0.0 {
                simd::axpy(ov, w, &v[(s * hkv + hkv_i) * d..(s * hkv + hkv_i) * d + d]);
            }
        }
    }
    out
}

#[test]
fn regression_parallel_rows_equal_the_sequential_loop_bit_for_bit() {
    // regression: attention ran single-threaded over (head, token), then over
    // copied K/V with `dot_f32(q, k)`; the parallel in-place rows (`dot(k, q)`) must
    // produce the same bits, for prefill (tq == tk) and decode-like (tq < tk) shapes.
    // Group sizes 1 (MHA), 2, 3 and 8 (MQA); the last shape spans many tasks.
    for (tq, hq, d, tk, hkv) in [(7, 4, 16, 7, 2), (1, 4, 16, 9, 2), (3, 6, 32, 11, 2), (5, 4, 16, 5, 4), (2, 8, 32, 9, 1), (8, 8, 64, 512, 4)] {
        let q = synthetic_floats(tq * hq * d, 1);
        let k = synthetic_floats(tk * hkv * d, 2);
        let v = synthetic_floats(tk * hkv * d, 3);
        let par_out = attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true);
        let seq_out = par::with_sequential(|| attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true));
        let want = reference(&q, &k, &v, (tq, hq, d), (tk, hkv));
        assert_eq!(par_out.len(), tq * hq * d);
        for ((a, b), c) in par_out.iter().zip(&seq_out).zip(&want) {
            assert_eq!(a.to_bits(), b.to_bits());
            assert_eq!(a.to_bits(), c.to_bits(), "tq={tq} tk={tk}");
        }
    }
}

#[test]
fn regression_an_f32_head_wider_than_512_attends() {
    // regression: the V row buffer was a 512-float stack array sliced `[..d]` for
    // every V format, so F32 attention (exempt from the quantized-cache limit)
    // panicked at d > 512.
    let (tq, hq, d, tk, hkv) = (2, 2, 576, 5, 1);
    let q = synthetic_floats(tq * hq * d, 4);
    let k = synthetic_floats(tk * hkv * d, 5);
    let v = synthetic_floats(tk * hkv * d, 6);
    let got = attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true);
    let want = reference(&q, &k, &v, (tq, hq, d), (tk, hkv));
    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn a_decode_with_two_kv_heads_splits_its_groups_and_keeps_the_bits() {
    // One token, 16 query heads over 2 K/V heads: 2 groups, fewer than the threads,
    // so each group's 8 query rows are split across units; every row must still be
    // the reference's, at any thread count.
    let (tq, hq, d, tk, hkv) = (1, 16, 64, 37, 2);
    for threads in [4, 8] {
        let plan = Plan::new((tq, hq / hkv, tk, hkv), threads, 1);
        assert!(plan.rows < hq / hkv, "{threads} threads: the groups are split ({plan:?})");
    }
    assert_eq!(Plan::new((tq, hq / hkv, tk, hkv), 2, 1).rows, hq / hkv, "a group per thread: whole groups");
    let q = synthetic_floats(tq * hq * d, 7);
    let k = synthetic_floats(tk * hkv * d, 8);
    let v = synthetic_floats(tk * hkv * d, 9);
    let want = reference(&q, &k, &v, (tq, hq, d), (tk, hkv));
    for got in [
        on_threads(4, || attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true)),
        par::with_sequential(|| attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true)),
    ] {
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
fn regression_a_verify_batch_reads_each_kv_row_once_and_keeps_the_bits() {
    // regression: a unit was one (token, K/V head), so a 5-token spec-decode verify
    // read every K/V row 5 times (attention cost 4x its one-token time). The tokens
    // of a decode-sized step now share one unit per K/V head (below the score
    // budget), with each row's causal horizon of its own.
    assert_eq!(Plan::new((5, 4, 4096, 8), 8, 1), Plan { tokens: 5, rows: 4 });
    assert_eq!(Plan::new((5, 4, 1 << 16, 8), 8, 1).tokens, 1, "the score budget caps a unit at a long context");
    assert_eq!(Plan::new((512, 4, 512, 8), 8, 1).tokens, MAX_UNIT_TOKENS);
    assert_eq!(Plan::new((20, 4, 64, 8), 8, 1).tokens, 10, "blocks are evened out");
    for (tq, hq, d, tk, hkv) in [(5, 16, 32, 40, 4), (5, 8, 32, 5, 2), (20, 4, 16, 64, 2)] {
        let q = synthetic_floats(tq * hq * d, 10);
        let k = synthetic_floats(tk * hkv * d, 11);
        let v = synthetic_floats(tk * hkv * d, 12);
        let want = reference(&q, &k, &v, (tq, hq, d), (tk, hkv));
        for got in [
            on_threads(3, || attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true)),
            par::with_sequential(|| attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true)),
        ] {
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "tq={tq} tk={tk}");
        }
    }
}

#[test]
fn regression_f16_keys_are_dequantized_once_per_unit_and_keep_the_bits() {
    // regression: an F16 key row went through the row kernel once per query row
    // (`dequant_dot`: dequantize, then `dot_f32(row, q)`), `reps` conversions per
    // row. Dequantizing it once per unit and running the same `dot_f32(row, q)` must
    // give the same bits: equal to F32 attention over the dequantized values.
    let (hq, d, tk, hkv) = (8, 64, 23, 2);
    let k = synthetic_floats(tk * hkv * d, 13);
    let v = synthetic_floats(tk * hkv * d, 14);
    let f16 = |x: &[f32]| -> Vec<u8> { x.iter().flat_map(|&v| bfi_gguf::f32_to_f16(v).to_le_bytes()).collect() };
    let (kb, vb) = (f16(&k), f16(&v));
    let ty = bfi_gguf::lookup_type(bfi_gguf::TYPE_F16).unwrap();
    let widen = |b: &[u8]| {
        let mut out = vec![0.0f32; tk * hkv * d];
        dequant_tensor(ty, b, &mut out).unwrap();
        out
    };
    let (kf, vf) = (widen(&kb), widen(&vb));
    let keys = Kernel::packed(bfi_gguf::TYPE_F16, &kb, d).unwrap().unwrap();
    assert!(keys.whole_row_dequant().is_some(), "F16 keys take the dequantize-once path");
    let values = Values::Packed { ty, bytes: &vb, row_bytes: 2 * d };
    for tq in [1, 5] {
        let q = synthetic_floats(tq * hq * d, 15 + tq as u32);
        let want = attention_rows(&q, &kf, &vf, (tq, hq, d), (tk, hkv), true);
        let got = on_threads(4, || attend(&q, keys, values, (tq, hq, d), (tk, hkv), true));
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "tq={tq}");
    }
}

#[test]
fn regression_a_short_f32_verify_has_slack_units_and_keeps_the_bits() {
    // regression: a 5- or 8-token verify over F32 K/V at a short context ran as one unit
    // per thread (8 K/V heads on 8 threads), so one slow thread set the step's time:
    // 1.2-1.5x the former per-token split at ctx 512. K/V read in place now cut the
    // token blocks finer, to IN_PLACE_UNITS_PER_THREAD units a thread; dequantized
    // rows (F16, packed V) keep one block, and a decode is unchanged.
    let units = |p: Plan, (tq, reps, hkv): (usize, usize, usize)| hkv * tq.div_ceil(p.tokens) * reps.div_ceil(p.rows);
    for tq in [5, 8] {
        let p = Plan::new((tq, 4, 512, 8), 8, IN_PLACE_UNITS_PER_THREAD);
        assert!(units(p, (tq, 4, 8)) >= 2 * 8, "tq={tq}: {p:?}");
        assert_eq!(Plan::new((tq, 4, 512, 8), 8, 1).tokens, tq, "dequantized rows keep one block");
    }
    let decode = (1, 4, 512, 8);
    assert_eq!(Plan::new(decode, 8, IN_PLACE_UNITS_PER_THREAD), Plan::new(decode, 8, 1), "a decode is unchanged");
    let (tq, hq, d, tk, hkv) = (8, 32, 32, 40, 8);
    let p = Plan::new((tq, hq / hkv, tk, hkv), 8, IN_PLACE_UNITS_PER_THREAD);
    assert!(p.tokens < tq, "the bits below come from a split plan: {p:?}");
    let q = synthetic_floats(tq * hq * d, 20);
    let k = synthetic_floats(tk * hkv * d, 21);
    let v = synthetic_floats(tk * hkv * d, 22);
    let want = reference(&q, &k, &v, (tq, hq, d), (tk, hkv));
    for got in [
        on_threads(8, || attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true)),
        par::with_sequential(|| attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true)),
    ] {
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
fn regression_the_score_budget_is_sized_from_a_units_own_rows() {
    // regression: the tokens a unit batches were sized from the whole group's scores
    // (`reps × tk`) even when the group's heads were then split across units, so a split
    // unit batched fewer tokens than its budget allows (here 4 rows × 4 tokens instead of
    // 1 row × 16). Every plan stays inside the budget, or batches one token.
    assert_eq!(Plan::new((16, 8, 4096, 1), 8, 1), Plan { tokens: 16, rows: 1 });
    for (tq, reps, tk, hkv) in [(16, 8, 4096, 1), (5, 4, 4096, 8), (8, 16, 8192, 2), (12, 4, 1 << 16, 2)] {
        for threads in [1, 4, 8, 16] {
            let p = Plan::new((tq, reps, tk, hkv), threads, 1);
            assert!(p.rows * p.tokens * tk <= UNIT_SCORES || p.tokens == 1, "{tq} {reps} {tk} {hkv} on {threads}: {p:?}");
        }
    }
}

#[test]
fn regression_a_prefills_short_last_chunk_stays_on_the_steps_pool() {
    // regression: windowed attention picked its pool from the chunk's queries, so the
    // 10-query tail of a 50-token prefill moved from rayon to the decode team while
    // rayon's threads still spun. The pool comes from the step's token count.
    let window = KeyWindow { keys: 20, n_tokens: 50 };
    assert_eq!(step_tokens(10, Some(window)), 50);
    assert!(!par::Pool::for_tokens(step_tokens(10, Some(window))).is_team());
    assert!(par::Pool::for_tokens(step_tokens(10, None)).is_team(), "a 10-token step of its own");
}

#[test]
fn regression_a_windowed_unit_scores_no_key_before_its_first_window() {
    // regression: a unit scored every key from 0, though none of its rows sees one before
    // its first row's window: a chunk of w queries, each over its last w keys, scored
    // w² + w(w - 1)/2 pairs. It now scores each unit's window plus the few keys its rows
    // are apart (0 + 1 + .. + 15 for 16 rows).
    let unit = MAX_UNIT_TOKENS;
    for w in [64, 256, 1024] {
        let scored: usize = (0..w)
            .step_by(unit)
            .map(|t0| {
                // Query t sees keys t..t + w, as `(first query value, keys seen, first key)`.
                let rows: Vec<_> = (t0..t0 + unit).map(|t| (0, t + w, t)).collect();
                key_runs(&rows).map(|(keys, r0)| keys.len() * (rows.len() - r0)).sum::<usize>()
            })
            .sum();
        assert_eq!(scored, w * w + w / unit * (unit * (unit - 1) / 2), "w={w}");
    }
}

#[test]
fn regression_score_scratch_and_masked_prefixes_are_local_to_the_unit() {
    // Exercise the actual non-panel unit on this thread. A nonzero head, an unaligned
    // first key and a window crossing a block boundary expose offset mistakes.
    let (h, hkv, d) = (1, 2, 32);
    for (tq, width) in [(1, 0), (3, 0), (1, 1), (3, attention_blocks::KEY_BLOCK + 1)] {
        let q = synthetic_floats(tq * hkv * d, 41);
        for first in [0, 3, 4099] {
            let span = width + tq - 1;
            let k = synthetic_floats((first + span) * hkv * d, 42);
            let v = synthetic_floats(k.len(), 43);
            let mut out = vec![0.0; tq * d];
            let mut pieces: Vec<_> = out.chunks_mut(d).enumerate()
                .map(|(t, out)| Piece { unit: (h, 0, 0), t, r0: 0, out }).collect();
            attend_unit(&mut pieces, &q, d, Kernel::F32(&k, d), Values::F32(&v), (h, hkv, 1),
                &|t| (first + t, first + t + width));
            let rows = ROWS.with(Cell::take);
            assert_eq!(SCORES.with(Cell::take).len(), tq * span, "first={first} width={width}");
            assert_eq!(rows.iter().map(|r| r.2).sum::<usize>(), tq * (tq - 1) / 2);
            for (t, got) in out.chunks_exact(d).enumerate() {
                let at = (first + t) * hkv * d;
                let end = at + width * hkv * d;
                let want = reference(&q[t * hkv * d..], &k[at..end], &v[at..end], (1, hkv, d), (width, hkv));
                let head = &want[h * d..(h + 1) * d];
                assert!(got.iter().zip(head).all(|(a, b)| a.to_bits() == b.to_bits()), "first={first} t={t}");
            }
        }
    }
}

#[test]
fn regression_packed_window_offsets_match_individually_trimmed_queries() {
    use crate::tensor::Storage;
    let (tq, hq, d, tk, hkv) = (3, 4, 32, 173, 2);
    let q = synthetic_floats(tq * hq * d, 51);
    let window = Some(KeyWindow { keys: 9, n_tokens: tq });
    for dtype in [DType::F16, DType::Q8_0] {
        let cache = |seed| {
            let mut c = CpuBackend.alloc(&[tk, hkv, d], dtype).unwrap();
            kv::store(&mut c, 0, &Tensor::f32(vec![tk, hkv, d], synthetic_floats(tk * hkv * d, seed))).unwrap();
            c
        };
        let (k, v) = (cache(52), cache(53));
        let Storage::Quant { ggml_id, bytes, .. } = &k.storage else { unreachable!() };
        let keys = Kernel::packed(*ggml_id, bytes, d).unwrap().unwrap();
        let Storage::Quant { bytes, .. } = &v.storage else { unreachable!() };
        let values = Values::Packed { ty: bfi_gguf::lookup_type(*ggml_id).unwrap(), bytes, row_bytes: bytes.len() / (tk * hkv) };
        let got = attend_window(&q, keys, values, (tq, hq, d), (tk, hkv), true, window);
        for (t, row) in got.chunks_exact(hq * d).enumerate() {
            let one = Tensor::f32(vec![1, hq, d], q[t * hq * d..(t + 1) * hq * d].to_vec());
            let want = kv::attention_windowed(&one, &k, &v, tk - tq + t + 1, window).unwrap();
            assert!(row.iter().zip(want.as_f32().unwrap()).all(|(a, b)| a.to_bits() == b.to_bits()), "{dtype:?} t={t}");
        }
    }
}

#[test]
fn regression_prefetching_ahead_stays_in_bounds_and_keeps_a_decodes_bits() {
    // regression: a decode's unit read one K/V head's rows a page apart, which the
    // hardware prefetcher does not follow; `prefetch_ahead` now hints the row
    // PREFETCH_KEYS keys on, from PREFETCH_MIN_KEYS keys. A hint must never touch past the
    // run or the slice, and the decode's bits stay those of the former loop.
    let (d, hkv) = (4, 2);
    let rows = vec![0.0f32; 6 * hkv * d];
    for end in [0, 1, PREFETCH_KEYS + 1, 40, PREFETCH_MIN_KEYS, PREFETCH_MIN_KEYS + PREFETCH_KEYS + 1] {
        for s in 0..end.max(1) {
            for h in 0..hkv {
                prefetch_ahead(&rows, (s, end, hkv, h), d);
                prefetch_ahead(&[0u8; 3], (s, end, hkv, h), 16);
            }
        }
    }
    for tk in [3, 70, PREFETCH_MIN_KEYS + 3] {
        let (tq, hq, d, hkv) = (1, 32, 128, 8);
        let q = synthetic_floats(tq * hq * d, 30);
        let k = synthetic_floats(tk * hkv * d, 31);
        let v = synthetic_floats(tk * hkv * d, 32);
        let want = reference(&q, &k, &v, (tq, hq, d), (tk, hkv));
        let got = on_threads(8, || attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true));
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "tk={tk}");
    }
}

#[test]
fn regression_a_decode_equals_its_prefill_row_for_every_cache_type_and_row_count() {
    // regression: a decode step kept to the per-pair loop; it now runs several rows per pass.
    // 1, 2 and 4 query heads per K/V head: a one-token step's units of as many rows, while
    // the prefill's units hold several tokens. Whichever loop each of them takes
    // (`attention_blocks::kernels`), a token's output bits are the same.
    let (tk, hq, d) = (19, 8, 64);
    let bits = |t: &Tensor| t.as_f32().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for hkv in [8, 4, 2] {
        assert_eq!(Plan::new((1, hq / hkv, tk, hkv), 1, IN_PLACE_UNITS_PER_THREAD).rows, hq / hkv);
        for dtype in [DType::F32, DType::F16, DType::Q8_0] {
            let cache = |seed: u32| {
                let mut c = CpuBackend.alloc(&[tk, hkv, d], dtype).unwrap();
                kv::store(&mut c, 0, &Tensor::f32(vec![tk, hkv, d], synthetic_floats(tk * hkv * d, seed))).unwrap();
                c
            };
            let (k, v) = (cache(31), cache(32));
            let q = synthetic_floats(tk * hq * d, 33);
            let prefill = bits(&kv::attention(&Tensor::f32(vec![tk, hq, d], q.clone()), &k, &v, tk).unwrap());
            for (t, (q, want)) in q.chunks_exact(hq * d).zip(prefill.chunks_exact(hq * d)).enumerate() {
                let one = Tensor::f32(vec![1, hq, d], q.to_vec());
                let got = [kv::attention(&one, &k, &v, t + 1).unwrap(), par::with_sequential(|| kv::attention(&one, &k, &v, t + 1).unwrap())];
                assert!(got.iter().all(|g| bits(g) == want), "{dtype:?}, {hkv} K/V heads, token {t}");
            }
        }
    }
}

#[test]
fn regression_a_prefill_by_panels_is_the_same_at_any_thread_count() {
    // regression: a unit's panels (`attention_panels`) depend on how many tokens the thread
    // count gives it.
    let (tq, hq, hkv, d) = (77, 6, 2, 64);
    let (q, k, v) = (synthetic_floats(tq * hq * d, 1), synthetic_floats(tq * hkv * d, 2), synthetic_floats(tq * hkv * d, 3));
    let want = reference(&q, &k, &v, (tq, hq, d), (tq, hkv));
    for threads in [1, 2, 3, 8, 64] {
        let got = on_threads(threads, || attention_rows(&q, &k, &v, (tq, hq, d), (tq, hkv), true));
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{threads} threads");
    }
}
