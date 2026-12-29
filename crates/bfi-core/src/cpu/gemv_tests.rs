//! The fused decode ops equal the unfused ones bit for bit. The reference is the
//! multi-token matmul path (`super::super::matmul`) called directly at one token, not
//! `matmul_q` (which itself routes one token through gemv).

use super::super::elementwise::silu_f;
use super::super::ggml_ty;
use super::super::matmul::{matmul_f32, matmul_quant};
use crate::tensor::Storage;
use crate::{Backend, CpuBackend, DType, Tensor};
use bfi_gguf::{lookup_type, synthetic_blocks, synthetic_floats};

fn weight(dtype: DType, n_out: usize, n_in: usize, seed: u32) -> Tensor {
    if dtype == DType::F32 {
        return Tensor::f32(vec![n_out, n_in], synthetic_floats(n_out * n_in, seed));
    }
    let ty = lookup_type(dtype.ggml_id()).unwrap();
    let bytes = synthetic_blocks(ty.id, n_out * n_in / ty.block_elems, seed).unwrap();
    CpuBackend.upload_quant(&[n_out, n_in], dtype, &bytes).unwrap()
}

/// `w · x` for the `x.len() / n_in` tokens of `x`, on the multi-token (non-gemv) path.
fn unfused(w: &Tensor, x: &[f32]) -> Vec<u32> {
    let (n_out, n_in) = (w.shape[0], w.shape[1]);
    let n_tokens = x.len() / n_in;
    let mut out = vec![0.0f32; n_tokens * n_out];
    match &w.storage {
        Storage::F32(wf) => matmul_f32(wf, x, &mut out, n_out, n_in),
        // From its GGUF rows, also where the decode under test reads interleaved groups.
        _ => matmul_quant(ggml_ty(w.dtype.ggml_id()).unwrap(), &w.packed_bytes().unwrap(), x, &mut out, n_tokens, n_out, n_in).unwrap(),
    }
    out.iter().map(|v| v.to_bits()).collect()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.as_f32().unwrap().iter().map(|v| v.to_bits()).collect()
}

fn f(bits: &[u32]) -> impl Iterator<Item = f32> + '_ {
    bits.iter().map(|&b| f32::from_bits(b))
}

/// Every weight format the decode path meets: the integer tiles (`Q4_K`, `Q6_K`,
/// `Q8_0`, `Q1_0`, `Q5_K`, `PQ2_0`, `PTQ1_0`) and F32.
const DTYPES: [DType; 8] = [
    DType::Q4_K,
    DType::Q6_K,
    DType::Q8_0,
    DType::Q1_0,
    DType::Q5_K,
    DType::PQ2_0,
    DType::PTQ1_0,
    DType::F32,
];

#[test]
fn regression_fused_qkv_equals_one_matmul_per_weight_bit_for_bit() {
    // regression: Q, K and V were three `matmul_q` calls (three quantizations of the
    // row, three parallel regions); one shared region must give the same bits, also
    // when the weights mix formats (Q4_K_M has Q4_K and Q6_K in one layer).
    let n_in = 512;
    let xs = synthetic_floats(n_in, 1);
    let x = Tensor::f32(vec![1, n_in], xs.clone());
    for (i, &a) in DTYPES.iter().enumerate() {
        let b = DTYPES[(i + 1) % DTYPES.len()];
        let ws = [weight(a, 40, n_in, 2), weight(b, 24, n_in, 3), weight(a, 9, n_in, 4)];
        let refs: Vec<&Tensor> = ws.iter().collect();
        let got = CpuBackend.matmul_many(&refs, &x).unwrap();
        for (g, w) in got.iter().zip(&ws) {
            assert_eq!(g.shape, vec![1, w.shape[0]], "{a:?}/{b:?}");
            assert_eq!(bits(g), unfused(w, &xs), "{a:?}/{b:?} {:?}", w.dtype);
            assert_eq!(bits(g), bits(&CpuBackend.matmul_q(w, &x).unwrap()), "matmul_q at one token is the gemv");
        }
    }
}

#[test]
fn regression_projection_jobs_keep_all_outputs_across_the_inline_limit() {
    let xs = synthetic_floats(256, 80);
    let x = Tensor::f32(vec![1, 256], xs.clone());
    let ws: Vec<_> = DTYPES.iter().enumerate().map(|(i, &d)| weight(d, 16 + i, 256, 81 + i as u32)).collect();
    let refs: Vec<_> = ws.iter().collect();
    for n in [0, 1, super::INLINE_JOBS, super::INLINE_JOBS + 1, refs.len()] {
        let got = super::matmul_many(&refs[..n], &x).unwrap().expect("fused");
        assert_eq!(got.len(), n);
        for (g, w) in got.iter().zip(&ws) {
            assert_eq!(bits(g), unfused(w, &xs), "{n} projections, {:?}", w.dtype);
        }
    }
}

#[test]
fn regression_fused_swiglu_and_residual_add_equal_the_composed_ops_bit_for_bit() {
    // regression: gate, up, swiglu, down and the residual adds were separate ops; the
    // epilogue-fused versions must give the same bits.
    let (n_in, n_ff) = (256, 72);
    let xs = synthetic_floats(n_in, 5);
    let x = Tensor::f32(vec![1, n_in], xs.clone());
    for dtype in DTYPES {
        let (gate, up) = (weight(dtype, n_ff, n_in, 6), weight(dtype, n_ff, n_in, 7));
        let got = CpuBackend.matmul_swiglu(&gate, &up, &x).unwrap();
        let (g, u) = (unfused(&gate, &xs), unfused(&up, &xs));
        let want: Vec<u32> = f(&g).zip(f(&u)).map(|(g, u)| (silu_f(g) * u).to_bits()).collect();
        assert_eq!(got.shape, vec![1, n_ff]);
        assert_eq!(bits(&got), want, "swiglu {dtype:?}");

        let w = weight(dtype, n_in, n_in, 8);
        let rs = synthetic_floats(n_in, 9);
        let residual = Tensor::f32(vec![1, n_in], rs.clone());
        let got = CpuBackend.matmul_add(&w, &x, &residual).unwrap();
        let want: Vec<u32> = rs.iter().zip(f(&unfused(&w, &xs))).map(|(r, y)| (r + y).to_bits()).collect();
        assert_eq!(got.shape, vec![1, n_in]);
        assert_eq!(bits(&got), want, "add {dtype:?}");
    }
}

#[test]
fn fused_ops_on_a_prefill_compose_the_unfused_ops() {
    let (n_in, t) = (256, 3);
    let xs = synthetic_floats(t * n_in, 10);
    let x = Tensor::f32(vec![t, n_in], xs.clone());
    let (gate, up) = (weight(DType::Q4_K, 16, n_in, 11), weight(DType::Q4_K, 16, n_in, 12));
    let got = CpuBackend.matmul_swiglu(&gate, &up, &x).unwrap();
    let want = crate::compose::matmul_swiglu(&CpuBackend, &gate, &up, &x).unwrap();
    assert_eq!(got.shape, vec![t, 16]);
    assert_eq!(bits(&got), bits(&want));
    let outs = CpuBackend.matmul_many(&[&gate, &up], &x).unwrap();
    assert_eq!(bits(&outs[1]), unfused(&up, &xs));
}

#[test]
fn a_decode_through_the_fused_ops_equals_its_prefill_row_bit_for_bit() {
    // The invariant the fused decode path must keep: a token's row of a batched
    // (prefill) matmul + epilogue equals its own fused one-token call, for every format.
    let (n_in, n_out, t) = (512, 33, 5);
    let xs = synthetic_floats(t * n_in, 13);
    for dtype in DTYPES {
        let (gate, up) = (weight(dtype, n_out, n_in, 14), weight(dtype, n_out, n_in, 15));
        let all = CpuBackend.matmul_swiglu(&gate, &up, &Tensor::f32(vec![t, n_in], xs.clone())).unwrap();
        let rows = CpuBackend.matmul_q(&gate, &Tensor::f32(vec![t, n_in], xs.clone())).unwrap();
        for i in 0..t {
            let one = Tensor::f32(vec![1, n_in], xs[i * n_in..(i + 1) * n_in].to_vec());
            let dec = CpuBackend.matmul_swiglu(&gate, &up, &one).unwrap();
            assert_eq!(bits(&dec)[..], bits(&all)[i * n_out..(i + 1) * n_out], "{dtype:?} token {i}");
            let dec = CpuBackend.matmul_q(&gate, &one).unwrap();
            assert_eq!(bits(&dec)[..], bits(&rows)[i * n_out..(i + 1) * n_out], "{dtype:?} token {i} matmul");
        }
    }
}

#[test]
fn regression_q1_0_multi_row_decode_equals_the_multi_token_path_bit_for_bit() {
    // regression: the Q1_0 decode ran the 1-row tile once per output row (a horizontal
    // sum and a serial FMA per 32 weights); the multi-row decode kernel
    // (`simd::decode_rows`) must give the same bits as the multi-token path, at row
    // counts off the 8-row pass (tails), for every epilogue, and against a prefill
    // batch long enough to run the repacked group kernels.
    assert_multi_row_decode_equals_the_multi_token_path(DType::Q1_0);
}

#[test]
fn regression_q8_0_multi_row_decode_equals_the_multi_token_path_bit_for_bit() {
    // regression: the Q8_0 decode ran the 1-row tile once per output row; it now runs
    // the 8-row decode pass (`simd::decode_rows`), which must keep the tile's bits. A
    // call mixing Q8_0 (no activation sums) with Q1_0 (sums) must too: the sums are
    // computed for the call only because Q1_0 reads them.
    assert_multi_row_decode_equals_the_multi_token_path(DType::Q8_0);
    let n_in = 1024;
    let xs = synthetic_floats(n_in, 34);
    let x = Tensor::f32(vec![1, n_in], xs.clone());
    let ws = [weight(DType::Q8_0, 41, n_in, 35), weight(DType::Q1_0, 17, n_in, 36)];
    let got = CpuBackend.matmul_many(&[&ws[0], &ws[1]], &x).unwrap();
    for (g, w) in got.iter().zip(&ws) {
        assert_eq!(bits(g), unfused(w, &xs), "mixed call, {:?}", w.dtype);
    }
}

#[test]
fn regression_q4_k_decode_equals_the_multi_token_path_bit_for_bit() {
    // regression: whatever kernel a Q4_K decode runs (the 1-row K tile) must give the same
    // bits as the multi-token path, at odd row counts, for every epilogue, and against a
    // prefill batch long enough to run the repacked group kernels.
    assert_decode_equals_the_multi_token_path_at(DType::Q4_K, &K_SHAPES);
}

#[test]
fn regression_q6_k_decode_equals_the_multi_token_path_bit_for_bit() {
    // regression: as Q4_K, for Q6_K (no mins: `S + M` folded as one integer).
    assert_decode_equals_the_multi_token_path_at(DType::Q6_K, &K_SHAPES);
}

#[test]
fn regression_q5_k_decode_equals_the_multi_token_path_bit_for_bit() {
    // regression: as Q4_K, for Q5_K (Q4_K plus the fifth bits).
    assert_decode_equals_the_multi_token_path_at(DType::Q5_K, &K_SHAPES);
}

#[test]
fn regression_a_call_mixing_k_quant_and_q8_0_decode_rows_equals_the_multi_token_path() {
    // regression: Q4_K_M layers mix Q4_K and Q6_K (Q8_K activations) with Q8_0 / Q1_0
    // (Q8_0 activations, Q1_0 with sums) in one call: every weight's kernel (tile or
    // decode rows) reads its own activation kind, and each must keep the multi-token bits.
    let n_in = 1024;
    let xs = synthetic_floats(n_in, 37);
    let x = Tensor::f32(vec![1, n_in], xs.clone());
    let ws = [
        weight(DType::Q4_K, 41, n_in, 38),
        weight(DType::Q6_K, 17, n_in, 39),
        weight(DType::Q8_0, 9, n_in, 40),
        weight(DType::Q1_0, 23, n_in, 41),
    ];
    let refs: Vec<&Tensor> = ws.iter().collect();
    let got = CpuBackend.matmul_many(&refs, &x).unwrap();
    for (g, w) in got.iter().zip(&ws) {
        assert_eq!(bits(g), unfused(w, &xs), "mixed call, {:?}", w.dtype);
    }
    let swiglu = CpuBackend.matmul_swiglu(&ws[0], &weight(DType::Q6_K, 41, n_in, 42), &x).unwrap();
    let up = unfused(&weight(DType::Q6_K, 41, n_in, 42), &xs);
    let want: Vec<u32> = f(&unfused(&ws[0], &xs)).zip(f(&up)).map(|(g, u)| (silu_f(g) * u).to_bits()).collect();
    assert_eq!(bits(&swiglu), want, "swiglu over Q4_K gate and Q6_K up");
}

#[test]
fn the_k_quant_formats_select_their_tile_for_decode() {
    // The K-quants resolve to their 1-row tile with no multi-row decode entry on the SIMD
    // tables (the scalar and wasm tables have no tiles).
    use super::Kernel;
    use crate::simd::{decode_step::StepKernel, level, QuantDot, QuantTile, SimdLevel};
    let n_in = 512;
    for dtype in [DType::Q4_K, DType::Q5_K, DType::Q6_K] {
        let ty = lookup_type(dtype.ggml_id()).unwrap();
        let bytes = synthetic_blocks(ty.id, 3 * n_in / ty.block_elems, 43).unwrap();
        let k = Kernel::packed(ty.id, &bytes, n_in).unwrap().expect("whole blocks");
        if matches!(level(), SimdLevel::Avx2Fma | SimdLevel::Neon) {
            match k {
                Kernel::Tile(QuantDot { tile: QuantTile::Q8K(..), .. }, StepKernel::Tile { .. }, _, rb) => {
                    assert_eq!(rb, n_in / ty.block_elems * ty.block_bytes, "{dtype:?}");
                }
                _ => panic!("{}: {dtype:?} does not decode on its tile", level().name()),
            }
        } else {
            assert!(!matches!(k, Kernel::Tile(..)), "{dtype:?}: no tile on {}", level().name());
        }
    }
}

#[test]
fn every_decode_step_of_every_type_gives_the_multi_token_bits() {
    // What makes the choice of a step (`cpu::decode_pick`) free, on the weight as the CPU stores it and
    // on GGUF rows: tile or 8-row pass, hints or none, whole tasks or a chunk (`end` past the call's rows).
    use super::{quantize_rows_into, rows_decode, ActBlock, Acts, BlockQ8K, BlockQ8_0, Kernel};
    let n_in = 1024;
    let xs = synthetic_floats(n_in, 51);
    let (mut q8k, mut q8_0) = (vec![BlockQ8K::ZERO; n_in / BlockQ8K::ELEMS], vec![BlockQ8_0::ZERO; n_in / BlockQ8_0::ELEMS]);
    quantize_rows_into(&xs, 1, n_in, &mut q8k);
    quantize_rows_into(&xs, 1, n_in, &mut q8_0);
    let mut sums = vec![0; q8_0.len()];
    rows_decode::act_sums(&q8_0, &mut sums);
    let acts = Acts { x: &xs, q8k: &q8k, q8_0: &q8_0, q8_0_sums: &sums };
    for (dtype, table) in DTYPES.into_iter().flat_map(|d| [(d, false), (d, d != DType::F32)]) {
        let mut w = weight(dtype, 41, n_in, 52);
        if table { w = CpuBackend.upload_table(&w.shape, dtype, &w.packed_bytes().unwrap()).unwrap() }
        let want = unfused(&w, &xs);
        let k = Kernel::of(&w, n_in).unwrap().expect("whole blocks");
        for c in 0..k.n_steps() {
            let (k, mut got) = (k.on_candidate(c), vec![f32::NAN; 41]);
            let (head, tail) = got.split_at_mut(24);
            k.dots(0, 41, &acts, head);
            k.dots(24, 41, &acts, tail);
            let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, want, "{dtype:?} candidate {c}");
        }
    }
}

#[test]
fn a_repeated_region_settles_on_samples_of_every_candidate() {
    // `run` hands out each candidate of a shape no other test has, on one thread (no other test
    // can hold the team); a sample counts for the step that ran, with the multi-token bits.
    use super::super::gemv_kernel::RAN;
    use super::decode_pick::{samples_of, Part, Shape};
    use super::{run, Epilogue, Job, Kernel};
    let (n_out, n_in) = (43, 768);
    let (w, xs) = (weight(DType::Q5_K, n_out, n_in, 71), synthetic_floats(n_in, 72));
    let want = unfused(&w, &xs);
    let k = Kernel::of(&w, n_in).unwrap().expect("whole blocks");
    let n = k.n_steps();
    if n < 2 || std::env::var_os("BFI_DECODE_STEP").is_some() {
        return;
    }
    let kind = |k: Kernel| if let Kernel::Tile(_, step, ..) = k { step.kind() } else { panic!("not a tile type") };
    let kinds: Vec<(bool, bool)> = (0..n).map(|c| kind(k.on_candidate(c))).collect();
    assert!(kinds[0] == (false, false) && (1..n).all(|c| !kinds[..c].contains(&kinds[c])), "the tile, then others: {kinds:?}");
    let shape = Shape::of([Part { job: 0, ..k.part() }].into_iter(), 1).unwrap();
    let seen = || samples_of(&shape).map_or(vec![0; n], |s| s.1);
    crate::par::with_sequential(|| {
        for _ in 0..5 * n + 1 {
            let before = seen();
            let mut out = vec![0.0f32; n_out];
            let ws = [&w];
            assert!(run(&xs, n_in, vec![Job { weights: &ws, epilogue: Epilogue::Store, out: &mut out }]).unwrap());
            assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);
            let timed = seen().iter().zip(&before).position(|(now, before)| now > before);
            assert!(timed.is_none_or(|c| RAN.take() == Some(kinds[c])), "candidate {timed:?} was timed, another ran");
        }
    });
    let (settled, seen) = samples_of(&shape).expect("the shape was timed");
    assert!(settled, "{seen:?}");
    assert!(seen.len() == n && seen.iter().all(|&s| s >= 2), "{seen:?}");
}

/// Shapes whose rows are whole K-quant super-blocks, with row counts off the 8-row pass.
const K_SHAPES: [(usize, usize); 6] = [(256, 1), (768, 7), (512, 9), (2048, 33), (1024, 150), (3072, 17)];

/// A one-token matmul / SwiGLU / residual add of `dtype` (a type with a multi-row decode
/// kernel) equals the multi-token path bit for bit, at row counts off the 8-row pass
/// (tails), and against a prefill batch long enough to run the repacked group kernels.
fn assert_multi_row_decode_equals_the_multi_token_path(dtype: DType) {
    use crate::simd::{decode_rows, level, SimdLevel};
    if matches!(level(), SimdLevel::Avx2Fma | SimdLevel::Neon) {
        // Else this would compare the tile with itself.
        assert!(decode_rows(dtype.ggml_id()).is_some(), "{} runs the multi-row {dtype:?} decode", level().name());
    }
    assert_decode_equals_the_multi_token_path_at(dtype, &[(128, 1), (384, 7), (512, 9), (2048, 33), (1024, 150)]);
}

/// [`assert_multi_row_decode_equals_the_multi_token_path`]'s comparison over the `(n_in, n_out)` shapes.
fn assert_decode_equals_the_multi_token_path_at(dtype: DType, shapes: &[(usize, usize)]) {
    let t = 64;
    for &(n_in, n_out) in shapes {
        let xs = synthetic_floats(t * n_in, 30);
        let one = &xs[..n_in];
        let x = Tensor::f32(vec![1, n_in], one.to_vec());
        let (w, up) = (weight(dtype, n_out, n_in, 31), weight(dtype, n_out, n_in, 32));
        let case = format!("{dtype:?} {n_out}x{n_in}");
        let want = unfused(&w, one);
        let got = CpuBackend.matmul_many(&[&w, &up], &x).unwrap();
        assert_eq!(bits(&got[0]), want, "{case} matmul_many");
        assert_eq!(bits(&got[1]), unfused(&up, one), "{case} matmul_many up");
        let batch = unfused(&w, &xs);
        assert_eq!(want[..], batch[..n_out], "{case}: the first token of a {t}-token batch");

        let swiglu = CpuBackend.matmul_swiglu(&w, &up, &x).unwrap();
        let fused: Vec<u32> = f(&want).zip(f(&unfused(&up, one))).map(|(g, u)| (silu_f(g) * u).to_bits()).collect();
        assert_eq!(bits(&swiglu), fused, "{case} swiglu");

        let rs = synthetic_floats(n_out, 33);
        let added = CpuBackend.matmul_add(&w, &x, &Tensor::f32(vec![1, n_out], rs.clone())).unwrap();
        let sum: Vec<u32> = rs.iter().zip(f(&want)).map(|(r, y)| (r + y).to_bits()).collect();
        assert_eq!(bits(&added), sum, "{case} add");
    }
}

#[test]
fn regression_reused_task_descriptors_leave_every_gemv_output_unchanged() {
    // regression: run_tasks built a Vec of tasks per region; it now keeps (job, row,
    // rows) descriptors in a reused per-thread buffer and runs them by index. Every
    // shape and format must give the multi-token path's bits, call after call (the
    // buffer reused, a larger region then a smaller one) and single-threaded too.
    for dtype in DTYPES {
        for _round in 0..2 {
            for &(n_in, n_out) in K_SHAPES.iter().rev() {
                let xs = synthetic_floats(n_in, 40);
                let x = Tensor::f32(vec![1, n_in], xs.clone());
                let ws = [weight(dtype, n_out, n_in, 41), weight(dtype, n_out + 3, n_in, 42), weight(dtype, 5, n_in, 43)];
                let refs: Vec<&Tensor> = ws.iter().collect();
                let case = format!("{dtype:?} {n_out}x{n_in}");
                for got in [CpuBackend.matmul_many(&refs, &x).unwrap(), crate::with_sequential(|| CpuBackend.matmul_many(&refs, &x).unwrap())] {
                    for (g, w) in got.iter().zip(&ws) {
                        assert_eq!(bits(g), unfused(w, &xs), "{case} {:?}", w.shape);
                    }
                }
                let (g, u) = (unfused(&ws[0], &xs), unfused(&weight(dtype, n_out, n_in, 44), &xs));
                let swiglu = CpuBackend.matmul_swiglu(&ws[0], &weight(dtype, n_out, n_in, 44), &x).unwrap();
                let want: Vec<u32> = f(&g).zip(f(&u)).map(|(g, u)| (silu_f(g) * u).to_bits()).collect();
                assert_eq!(bits(&swiglu), want, "{case} swiglu");
                let rs = synthetic_floats(n_out, 45);
                let added = CpuBackend.matmul_add(&ws[0], &x, &Tensor::f32(vec![1, n_out], rs.clone())).unwrap();
                let sum: Vec<u32> = rs.iter().zip(f(&g)).map(|(r, y)| (r + y).to_bits()).collect();
                assert_eq!(bits(&added), sum, "{case} add");
            }
        }
    }
}

#[test]
fn single_thread_and_parallel_fused_calls_agree_bit_for_bit() {
    let n_in = 1024;
    let x = Tensor::f32(vec![1, n_in], synthetic_floats(n_in, 16));
    let r = Tensor::f32(vec![1, 1000], synthetic_floats(1000, 18));
    for dtype in DTYPES {
        let w = weight(dtype, 1000, n_in, 17);
        let par = CpuBackend.matmul_add(&w, &x, &r).unwrap();
        let seq = crate::with_sequential(|| CpuBackend.matmul_add(&w, &x, &r).unwrap());
        assert_eq!(bits(&par), bits(&seq), "{dtype:?}");
    }
}

#[test]
fn the_row_gemv_matches_a_dequantized_dot() {
    // The GPU backend's host fallback (formerly `fused_gemv`): f32 activations, every
    // format the GPU GEMVs take.
    let (n_out, n_in) = (6, 256);
    let x: Vec<f32> = (0..n_in).map(|i| 0.01 * (i as f32 + 1.0)).collect();
    for ty_id in [bfi_gguf::TYPE_PQ2_0, bfi_gguf::TYPE_PTQ1_0, bfi_gguf::TYPE_Q1_0] {
        let ty = lookup_type(ty_id).unwrap();
        let bytes = synthetic_blocks(ty_id, n_out * n_in / ty.block_elems, 21).unwrap();
        let got = crate::row_gemv(ty_id, &bytes, &x, n_out, n_in).unwrap();
        let rb = n_in / ty.block_elems * ty.block_bytes;
        let want: Vec<f32> = bytes.chunks_exact(rb).map(|row| crate::simd::dequant_dot(ty, row, &x)).collect();
        let err = crate::max_rel_err(&got, &want);
        assert!(err <= 1e-3, "{}: rel err {err}", ty.name);
    }
    assert!(crate::row_gemv(bfi_gguf::TYPE_Q1_0, &[0; 3], &x, n_out, n_in).is_err(), "wrong byte count is an error");
}
