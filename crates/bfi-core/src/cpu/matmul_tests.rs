use crate::simd::act::effective_activations;
use crate::{Backend, CpuBackend, DType, Tensor};
use bfi_gguf::{
    lookup_type, synthetic_blocks, synthetic_floats, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0,
};

fn quant(dtype: DType, n_out: usize, n_in: usize, seed: u32) -> Tensor {
    let ty = lookup_type(dtype.ggml_id()).unwrap();
    let bytes = synthetic_blocks(ty.id, n_out * n_in / ty.block_elems, seed).unwrap();
    CpuBackend
        .upload_quant(&[n_out, n_in], dtype, &bytes)
        .unwrap()
}

#[test]
fn regression_quant_matmul_matches_the_dequantized_f32_matmul() {
    // regression: K-quant rows were dequantized into a fresh n_in Vec per row per
    // token; the fused / SIMD row kernels must still compute the same product. On
    // the integer path that product is over the 8-bit activations the kernels see.
    for (dtype, id) in [
        (DType::Q4_K, TYPE_Q4_K),
        (DType::Q6_K, TYPE_Q6_K),
        (DType::Q8_0, TYPE_Q8_0),
    ] {
        let (n_out, n_in) = (24, 512);
        let w = quant(dtype, n_out, n_in, id);
        let wf = CpuBackend.dequant(&w).unwrap();
        for n_tokens in [1, 5] {
            let xv = synthetic_floats(n_tokens * n_in, 9);
            let x_seen = effective_activations(id, &xv, n_in);
            let x = Tensor::f32(vec![n_tokens, n_in], xv);
            let got = CpuBackend.matmul_q(&w, &x).unwrap();
            let want = CpuBackend
                .matmul_q(&wf, &Tensor::f32(vec![n_tokens, n_in], x_seen))
                .unwrap();
            assert_eq!(got.shape, vec![n_tokens, n_out]);
            for (g, r) in got.as_f32().unwrap().iter().zip(want.as_f32().unwrap()) {
                assert!(
                    (g - r).abs() <= 1e-4 * r.abs().max(1.0),
                    "{dtype:?} t={n_tokens}: {g} vs {r}"
                );
            }
        }
    }
}

#[test]
fn prefill_rows_equal_decode_rows_bit_for_bit() {
    for dtype in [
        DType::Q4_K,
        DType::Q5_K,
        DType::Q6_K,
        DType::Q8_0,
        DType::Q1_0,
        DType::PQ2_0,
    ] {
        let (n_out, n_in, n_tokens) = (9, 512, 4);
        let w = quant(dtype, n_out, n_in, 3);
        let xs = synthetic_floats(n_tokens * n_in, 4);
        let all = CpuBackend
            .matmul_q(&w, &Tensor::f32(vec![n_tokens, n_in], xs.clone()))
            .unwrap();
        for t in 0..n_tokens {
            let one = Tensor::f32(vec![1, n_in], xs[t * n_in..(t + 1) * n_in].to_vec());
            let dec = CpuBackend.matmul_q(&w, &one).unwrap();
            let row = &all.as_f32().unwrap()[t * n_out..(t + 1) * n_out];
            let same = row
                .iter()
                .zip(dec.as_f32().unwrap())
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "{dtype:?} token {t}: prefill row differs from decode");
        }
    }
}

#[test]
fn regression_tiled_prefill_equals_single_token_decodes_bit_for_bit() {
    // regression: prefill now quantizes the activations once and runs multi-token
    // tiles (with narrower tail tiles and more than one row task); every token's
    // row must still equal its own 1-token decode, bit for bit, at any count.
    for dtype in [DType::Q4_K, DType::Q6_K, DType::Q8_0, DType::Q1_0] {
        let (n_out, n_in) = (37, 512);
        let w = quant(dtype, n_out, n_in, 11);
        for n_tokens in [2, 3, 4, 5, 8, 9, 13, 17, 67, 99] {
            let xs = synthetic_floats(n_tokens * n_in, 12 + n_tokens as u32);
            let all = CpuBackend
                .matmul_q(&w, &Tensor::f32(vec![n_tokens, n_in], xs.clone()))
                .unwrap();
            for t in 0..n_tokens {
                let one = Tensor::f32(vec![1, n_in], xs[t * n_in..(t + 1) * n_in].to_vec());
                let dec = CpuBackend.matmul_q(&w, &one).unwrap();
                let row = &all.as_f32().unwrap()[t * n_out..(t + 1) * n_out];
                for (o, (a, b)) in row.iter().zip(dec.as_f32().unwrap()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{dtype:?} n={n_tokens} token {t} row {o}: {a} vs {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn regression_f16_weights_keep_the_whole_row_dequant_bits() {
    // regression: F16/BF16 rows (no vec_dot) were "dequantize the whole row, then one
    // dot"; the fallback must keep those exact bits (wasm numerics depend on it), so
    // it equals the f32 matmul over the dequantized weights bit for bit.
    let (n_out, n_in) = (3, 600);
    let wf = synthetic_floats(n_out * n_in, 5);
    let bytes: Vec<u8> = wf
        .iter()
        .flat_map(|&v| bfi_gguf::f32_to_f16(v).to_le_bytes())
        .collect();
    let w = CpuBackend
        .upload_quant(&[n_out, n_in], DType::F16, &bytes)
        .unwrap();
    let x = Tensor::f32(vec![1, n_in], synthetic_floats(n_in, 6));
    let got = CpuBackend.matmul_q(&w, &x).unwrap();
    let want = CpuBackend
        .matmul_q(&CpuBackend.dequant(&w).unwrap(), &x)
        .unwrap();
    for (g, r) in got.as_f32().unwrap().iter().zip(want.as_f32().unwrap()) {
        assert_eq!(g.to_bits(), r.to_bits(), "{g} vs {r}");
    }
}

#[test]
fn regression_multi_token_swiglu_and_add_run_one_fused_region_with_the_composed_bits() {
    // regression: past one token `matmul_swiglu` composed two matmuls and a swiglu
    // pass (`matmul_add` a matmul and an add). One tiled region, the activations
    // quantized once and the epilogue applied in place, must give the same bits, on
    // the tiles and on the repacked groups (40 tokens), with gate and up of two
    // types; gate and up reading different activation formats still compose.
    use super::Epilogue;
    use crate::simd::{quant_dot, QuantTile};
    let reads_q8k = |d: DType| quant_dot(d.ggml_id()).map(|q| matches!(q.tile, QuantTile::Q8K(..)));
    let b = CpuBackend;
    let (n_out, n_in) = (40, 512);
    for (gd, ud) in [
        (DType::Q4_K, DType::Q4_K),
        (DType::Q4_K, DType::Q6_K),
        (DType::Q8_0, DType::Q8_0),
        (DType::Q1_0, DType::Q1_0),
        (DType::Q8_0, DType::Q4_K),
    ] {
        let (gate, up) = (quant(gd, n_out, n_in, 21), quant(ud, n_out, n_in, 22));
        let fuses = matches!((reads_q8k(gd), reads_q8k(ud)), (Some(g), Some(u)) if g == u);
        for n_tokens in [2, 5, 9, 40] {
            let x = Tensor::f32(vec![n_tokens, n_in], synthetic_floats(n_tokens * n_in, 23));
            let r = Tensor::f32(vec![n_tokens, n_out], synthetic_floats(n_tokens * n_out, 24));
            let same = |a: &Tensor, b: &Tensor| {
                a.shape == b.shape && a.as_f32().unwrap().iter().zip(b.as_f32().unwrap()).all(|(x, y)| x.to_bits() == y.to_bits())
            };
            let swiglu = b.matmul_swiglu(&gate, &up, &x).unwrap();
            assert!(same(&swiglu, &crate::compose::matmul_swiglu(&b, &gate, &up, &x).unwrap()), "{gd:?}/{ud:?} t={n_tokens} swiglu");
            let add = b.matmul_add(&gate, &x, &r).unwrap();
            assert!(same(&add, &crate::compose::matmul_add(&b, &gate, &x, &r).unwrap()), "{gd:?} t={n_tokens} add");
            let ran = super::matmul_fused(&[&gate, &up], &x, Epilogue::SwiGlu).unwrap().is_some();
            assert_eq!(ran, fuses, "{gd:?}/{ud:?}: the fused region ran");
            assert_eq!(super::matmul_fused(&[&gate], &x, Epilogue::Add(r.as_f32().unwrap())).unwrap().is_some(), reads_q8k(gd).is_some());
        }
    }
}

#[test]
fn regression_swiglu_into_spare_memory_gives_the_bits_of_a_new_buffer() {
    // regression: every layer of a prompt took new pages for its hidden rows. In reused memory
    // nothing of what it held may show, at any width, thread count or path: groups, tiles, the
    // one-token kernels, two activation formats that do not fuse.
    let b = CpuBackend;
    let (n_out, n_in) = (150, 512);
    for (gd, ud) in [(DType::Q4_K, DType::Q4_K), (DType::Q6_K, DType::Q4_K), (DType::Q8_0, DType::Q8_0), (DType::Q1_0, DType::Q1_0), (DType::Q8_0, DType::Q4_K)] {
        let (gate, up) = (quant(gd, n_out, n_in, 41), quant(ud, n_out, n_in, 42));
        for n_tokens in [1, 2, 9, 40, 99] {
            let x = Tensor::f32(vec![n_tokens, n_in], synthetic_floats(n_tokens * n_in, 43));
            let bits = |t: Tensor| (t.as_f32().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), t.shape);
            let want = bits(b.matmul_swiglu(&gate, &up, &x).unwrap());
            for held in [n_tokens * n_out, 200 * n_out, 3] {
                let run = || bits(b.matmul_swiglu_in(vec![f32::NAN; held], &gate, &up, &x).unwrap().0);
                assert_eq!(run(), want, "{gd:?}/{ud:?} t={n_tokens} spare={held}");
                assert_eq!(crate::par::with_sequential(run), want, "{gd:?}/{ud:?} t={n_tokens} spare={held}, sequential");
                for threads in [1, 2, 3, 4] {
                    assert_eq!(crate::par::on_threads(threads, run), want, "{gd:?}/{ud:?} t={n_tokens} spare={held}, {threads} threads");
                }
            }
        }
    }
}

#[test]
fn regression_a_multi_token_swiglu_result_is_written_in_the_spare_memory() {
    // regression: equal bits alone also pass when the spare is freed and a new buffer taken.
    use crate::simd::quant_dot;
    if quant_dot(DType::Q4_K.ggml_id()).is_none() {
        // Without one the call composes and frees the spare.
        return crate::skip_test("no Q4_K integer kernel at this SIMD level");
    }
    let (n_tokens, n_out, n_in) = (5, 40, 512);
    let (gate, up) = (quant(DType::Q4_K, n_out, n_in, 51), quant(DType::Q4_K, n_out, n_in, 52));
    let x = Tensor::f32(vec![n_tokens, n_in], synthetic_floats(n_tokens * n_in, 53));
    let spare = vec![f32::NAN; n_tokens * n_out];
    let at = spare.as_ptr();
    let (got, reusable) = CpuBackend.matmul_swiglu_in(spare, &gate, &up, &x).unwrap();
    assert_eq!(got.as_f32().unwrap().as_ptr(), at);
    assert!(reusable);
}

#[test]
fn regression_a_swiglu_result_that_did_not_fuse_is_not_reported_reusable() {
    // regression: the caller kept any multi-token result as its next spare, also one from a
    // path that never writes into a spare.
    let (n_out, n_in) = (40, 512);
    let f32s = |rows: usize, seed| Tensor::f32(vec![rows, n_in], synthetic_floats(rows * n_in, seed));
    let q4 = quant(DType::Q4_K, n_out, n_in, 61);
    for (case, gate, up, n_tokens) in [
        ("F32", f32s(n_out, 62), f32s(n_out, 63), 5),
        ("two activation formats", quant(DType::Q8_0, n_out, n_in, 64), q4.clone(), 5),
        ("one-token GEMV", q4.clone(), q4, 1),
    ] {
        let (_, reusable) = CpuBackend.matmul_swiglu_in(Vec::new(), &gate, &up, &f32s(n_tokens, 65)).unwrap();
        assert!(!reusable, "{case}");
    }
}

#[test]
#[ignore]
fn time_fused_vs_composed_swiglu() {
    // Qwen3-4B's FFN (gate/up [9728, 2560] Q4_K) at spec-decode verify widths:
    // the fused region vs two matmuls + swiglu, interleaved in one process.
    let (n_out, n_in) = (9728, 2560);
    let (gate, up) = (quant(DType::Q4_K, n_out, n_in, 31), quant(DType::Q4_K, n_out, n_in, 32));
    let b = CpuBackend;
    for n_tokens in [2usize, 5, 8] {
        let x = Tensor::f32(vec![n_tokens, n_in], synthetic_floats(n_tokens * n_in, 33));
        let time = |f: &dyn Fn() -> Tensor| {
            let t0 = std::time::Instant::now();
            for _ in 0..10 {
                std::hint::black_box(f());
            }
            t0.elapsed().as_secs_f64() * 1e6 / 10.0
        };
        let (mut fused, mut composed) = (Vec::new(), Vec::new());
        for _ in 0..7 {
            fused.push(time(&|| b.matmul_swiglu(&gate, &up, &x).unwrap()));
            composed.push(time(&|| crate::compose::matmul_swiglu(&b, &gate, &up, &x).unwrap()));
        }
        fused.sort_by(f64::total_cmp);
        composed.sort_by(f64::total_cmp);
        eprintln!("t={n_tokens}: fused median {:.0} us, composed median {:.0} us", fused[3], composed[3]);
    }
}

#[test]
fn a_type_says_which_activation_blocks_its_products_read_where_it_has_an_integer_kernel() {
    for (id, block) in [(TYPE_Q8_0, 32), (TYPE_Q4_K, 256), (TYPE_Q6_K, 256)] {
        let want = crate::simd::quant_dot(id).map(|_| block);
        assert_eq!(super::activation_block(id, 512), want, "type {id}");
        assert_eq!(super::activation_block(id, 520), None, "type {id}: a row of part of a block");
    }
    for id in [bfi_gguf::TYPE_F32, bfi_gguf::TYPE_F16] {
        assert_eq!(super::activation_block(id, 512), None, "type {id}");
    }
}

#[test]
fn regression_a_one_token_f32_matmul_splits_its_rows_and_keeps_the_bits() {
    // regression: `matmul_f32` split work by token only, so one token (a weight the
    // gemv cannot take) ran on one thread. Row chunks must give the same bits.
    let (n_out, n_in) = (300, 64);
    for threads in [2, 8] {
        let chunk = super::f32_chunk(n_out, n_out, threads);
        assert!(chunk < n_out && n_out.div_ceil(chunk) >= threads, "{threads} threads: {chunk}-row chunks of {n_out}");
    }
    assert_eq!(super::f32_chunk(n_out, 3 * n_out, 8), n_out, "a token's row per task");
    let w = synthetic_floats(n_out * n_in, 1);
    let x = synthetic_floats(n_in, 2);
    let mut par_out = vec![0.0f32; n_out];
    super::matmul_f32(&w, &x, &mut par_out, n_out, n_in);
    let mut seq_out = vec![0.0f32; n_out];
    crate::with_sequential(|| super::matmul_f32(&w, &x, &mut seq_out, n_out, n_in));
    for (o, (a, b)) in par_out.iter().zip(&seq_out).enumerate() {
        let want = crate::simd::dot_f32(&w[o * n_in..(o + 1) * n_in], &x);
        assert_eq!(a.to_bits(), want.to_bits(), "row {o}");
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
