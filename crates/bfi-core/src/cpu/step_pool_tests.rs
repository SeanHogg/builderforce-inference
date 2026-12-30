//! The matmuls of a step that splits its rows into batches (`par::in_step`), as the experts of
//! a layer do.

use bfi_gguf::{lookup_type, synthetic_blocks, synthetic_floats};

use super::gemv::Kernel;
use super::decode_step_report;
use crate::par::{in_step, pools_picked, DECODE_MAX_TOKENS};
use crate::{Backend, CpuBackend, DType, Tensor};

const N_IN: usize = 256;

fn weight(dtype: DType, n_out: usize, seed: u32) -> Tensor {
    if dtype == DType::F32 {
        return Tensor::f32(vec![n_out, N_IN], synthetic_floats(n_out * N_IN, seed));
    }
    let blocks = n_out * N_IN / lookup_type(dtype.ggml_id()).unwrap().block_elems;
    let bytes = synthetic_blocks(dtype.ggml_id(), blocks, seed).unwrap();
    CpuBackend.upload_quant(&[n_out, N_IN], dtype, &bytes).unwrap()
}

/// What an expert runs over `x`, into a spare that holds other values.
fn products(gate: &Tensor, up: &Tensor, x: &Tensor) -> [Vec<u32>; 2] {
    let spare = || vec![f32::NAN; x.shape[0] * gate.shape[0]];
    let hidden = CpuBackend.matmul_swiglu_in(spare(), gate, up, x).unwrap().0;
    let y = CpuBackend.matmul_q_in(spare(), gate, x).unwrap();
    [hidden, y].map(|t| t.as_f32().unwrap().iter().map(|v| v.to_bits()).collect())
}

#[test]
fn batches_of_a_prompt_run_on_its_pool_and_time_no_decode_region() {
    // Row counts no other test has: a decode's timings are kept by them.
    for (dtype, n_out) in [(DType::F32, 211), (DType::Q8_0, 223), (DType::Q4_K, 227)] {
        let (gate, up) = (weight(dtype, n_out, 1), weight(dtype, n_out, 2));
        let batches = [1, 5, DECODE_MAX_TOKENS + 4].map(|n| Tensor::f32(vec![n, N_IN], synthetic_floats(n * N_IN, 3)));
        let timed = || decode_step_report().iter().any(|line| line.contains(&format!(" {n_out} rows")));

        let mut prompt = Vec::new();
        let (team, rayon) = pools_picked(|| {
            in_step(100, || prompt.extend(batches.iter().map(|x| products(&gate, &up, x))));
        });
        assert!(team == 0 && rayon > 0, "{dtype:?}: {team} regions on the team, {rayon} on rayon");
        assert!(!timed(), "{dtype:?}: a prompt's row was timed as a decode");

        let alone: Vec<_> = batches.iter().map(|x| products(&gate, &up, x)).collect();
        assert!(prompt == alone, "{dtype:?}: the bits depend on the pool");
        let steps = Kernel::of(&gate, N_IN).unwrap().map_or(1, |k| k.n_steps());
        if steps > 1 && std::env::var_os("BFI_DECODE_STEP").is_none() {
            assert!(timed(), "{dtype:?}: a one-token step is timed");
        }

        let (team, rayon) = pools_picked(|| in_step(6, || drop(products(&gate, &up, &batches[0]))));
        assert!(team > 0 && rayon == 0, "{dtype:?}: a small step stays on the team");
    }
}

#[test]
fn one_row_of_a_prompt_hands_its_memory_on() {
    let (gate, up) = (weight(DType::Q8_0, 229, 1), weight(DType::Q8_0, 229, 2));
    let x = Tensor::f32(vec![1, N_IN], synthetic_floats(N_IN, 3));
    let spare = vec![0.0; 4 * 229];
    let at = spare.as_ptr();
    let (hidden, reusable) = in_step(100, || CpuBackend.matmul_swiglu_in(spare, &gate, &up, &x)).unwrap();
    // A level with no integer kernels composes the product and keeps nothing.
    assert_eq!(reusable, crate::simd::quant_dot(bfi_gguf::TYPE_Q8_0).is_some());
    assert!(!reusable || hidden.as_f32().unwrap().as_ptr() == at);
}
