//! Tests of the GPU backend and the fused GEMVs against the CPU backend.

use super::*;
use crate::{max_rel_err, row_gemv};
use crate::simd::act::activation_error_bound;
use crate::{open_backend, DEVICE_PROBE_ORDER};
use bfi_gguf::quantize_row_pq2_0;

fn first_gpu() -> Option<DeviceKind> {
    crate::gpu_or_skip(
        DEVICE_PROBE_ORDER
            .into_iter()
            .find(|k| *k != DeviceKind::Cpu && probe(*k)),
        "the GpuBackend tests",
    )
}

fn synthetic_pq2(n_out: usize, n_in: usize) -> (Vec<u8>, Vec<f32>) {
    let n_blocks = n_in / 128;
    let mut bytes = Vec::with_capacity(n_out * n_blocks * 34);
    for o in 0..n_out {
        let mut row = vec![0.25f32 * (o as f32 + 1.0); 128];
        row[0] = 1.0;
        let mut block = vec![0u8; 34];
        quantize_row_pq2_0(&row, &mut block);
        for _ in 0..n_blocks {
            bytes.extend_from_slice(&block);
        }
    }
    let x: Vec<f32> = (0..n_in).map(|i| 0.01 * (i as f32 + 1.0)).collect();
    (bytes, x)
}

#[test]
fn fused_gemv_matches_cpu_backend() {
    let cpu = CpuBackend;
    let (bytes, x) = synthetic_pq2(4, 128);
    let w = cpu.upload_quant(&[4, 128], DType::PQ2_0, &bytes).unwrap();
    let xt = cpu.upload_f32(&[1, 128], &x).unwrap();
    let y_cpu = cpu.matmul_q(&w, &xt).unwrap();
    let y_fused = row_gemv(bfi_gguf::TYPE_PQ2_0, &bytes, &x, 4, 128).unwrap();
    let err = max_rel_err(y_cpu.as_f32().unwrap(), &y_fused);
    assert!(err <= 1e-3, "rel err {err}");
}

#[test]
fn gpu_pq2_matches_cpu_when_device_present() {
    let Some(kind) = first_gpu() else {
        // No compiled GPU feature / no device: CPU-only reference already
        // covered by fused_gemv_matches_cpu_backend.
        return;
    };
    let gpu = open_backend(kind).expect("probe said the device is present");
    let cpu = CpuBackend;
    let (bytes, x) = synthetic_pq2(4, 128);
    let w = cpu.upload_quant(&[4, 128], DType::PQ2_0, &bytes).unwrap();
    let xt = cpu.upload_f32(&[1, 128], &x).unwrap();
    let y_cpu = cpu.matmul_q(&w, &xt).unwrap();
    let y_gpu = gpu.matmul_q(&w, &xt).unwrap();
    let err = max_rel_err(y_gpu.as_f32().unwrap(), y_cpu.as_f32().unwrap());
    assert!(
        err <= 1e-3,
        "GPU vs CPU rel err {err} gpu={:?} cpu={:?}",
        y_gpu.as_f32().unwrap(),
        y_cpu.as_f32().unwrap()
    );
}

#[test]
fn gpu_ptq1_matches_cpu_when_device_present() {
    let Some(kind) = first_gpu() else {
        return;
    };
    let gpu = open_backend(kind).expect("probe said the device is present");
    let cpu = CpuBackend;
    let mut bytes = vec![0u8; 28];
    bytes[26..28].copy_from_slice(&0x4000u16.to_le_bytes());
    let w = cpu.upload_quant(&[1, 128], DType::PTQ1_0, &bytes).unwrap();
    let xt = cpu.upload_f32(&[1, 128], &[1.0f32; 128]).unwrap();
    let y_cpu = cpu.matmul_q(&w, &xt).unwrap();
    let y_gpu = gpu.matmul_q(&w, &xt).unwrap();
    let err = max_rel_err(y_gpu.as_f32().unwrap(), y_cpu.as_f32().unwrap());
    assert!(err <= 1e-3, "GPU vs CPU rel err {err}");
}

fn synthetic_q1(n_out: usize, n_in: usize) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(n_out * (n_in / 128) * 18);
    for o in 0..n_out {
        for b in 0..n_in / 128 {
            let row: Vec<f32> = (0..128)
                .map(|j| (((o * 31 + b * 7 + j * 13) % 17) as f32 - 8.0) * 0.05)
                .collect();
            let mut block = vec![0u8; 18];
            bfi_gguf::quantize_row_q1_0(&row, &mut block);
            bytes.extend_from_slice(&block);
        }
    }
    let x: Vec<f32> = (0..n_in).map(|i| ((i % 11) as f32 - 5.0) * 0.02).collect();
    (bytes, x)
}

/// In production the GPU multiplies the raw f32 activations while the CPU's integer path
/// multiplies their 8-bit copy, so the two legitimately differ. Pin that difference: per
/// row, `|cpu − f32 result| ≤ Σ|w_i|·d_i/2` (`activation_error_bound`) plus float slack.
fn assert_cpu_within_activation_bound(cpu: &[f32], raw: &[f32], bytes: &[u8], x: &[f32]) {
    let n_in = x.len();
    let ty = bfi_gguf::lookup_type(bfi_gguf::TYPE_Q1_0).unwrap();
    let mut w = vec![0.0f32; cpu.len() * n_in];
    bfi_gguf::dequant_tensor(ty, bytes, &mut w).unwrap();
    for (o, (c, r)) in cpu.iter().zip(raw).enumerate() {
        let wr = &w[o * n_in..(o + 1) * n_in];
        let bound = activation_error_bound(bfi_gguf::TYPE_Q1_0, wr, x);
        let mag: f32 = wr.iter().zip(x).map(|(a, b)| (a * b).abs()).sum();
        let slack = 1e-4 * mag.max(1.0);
        assert!(
            (c - r).abs() <= bound + slack,
            "row {o}: cpu {c} vs raw-f32 {r}, 8-bit bound {bound}"
        );
    }
}

#[test]
fn fused_q1_matches_cpu_backend() {
    let cpu = CpuBackend;
    let (bytes, x) = synthetic_q1(5, 256);
    let w = cpu.upload_quant(&[5, 256], DType::Q1_0, &bytes).unwrap();
    let xt = cpu.upload_f32(&[1, 256], &x).unwrap();
    let y_cpu = cpu.matmul_q(&w, &xt).unwrap();
    // The CPU's integer path multiplies 8-bit activations: the reference sees them too.
    let x_seen = crate::simd::act::effective_activations(bfi_gguf::TYPE_Q1_0, &x, 256);
    let y_fused = row_gemv(bfi_gguf::TYPE_Q1_0, &bytes, &x_seen, 5, 256).unwrap();
    let err = max_rel_err(y_cpu.as_f32().unwrap(), &y_fused);
    assert!(err <= 1e-3, "rel err {err}");
    // Raw f32 activations, as the GPU sees them in production.
    let y_raw = row_gemv(bfi_gguf::TYPE_Q1_0, &bytes, &x, 5, 256).unwrap();
    assert_cpu_within_activation_bound(y_cpu.as_f32().unwrap(), &y_raw, &bytes, &x);
}

#[test]
fn gpu_q1_matches_cpu_when_device_present() {
    let Some(kind) = first_gpu() else {
        return;
    };
    let gpu = open_backend(kind).expect("probe said the device is present");
    let cpu = CpuBackend;
    let (bytes, x) = synthetic_q1(70, 384);
    let w = cpu.upload_quant(&[70, 384], DType::Q1_0, &bytes).unwrap();
    let xt = cpu.upload_f32(&[1, 384], &x).unwrap();
    let y_cpu = cpu.matmul_q(&w, &xt).unwrap();
    // The CPU's integer path multiplies 8-bit activations: the GPU gets those too.
    let x_seen = crate::simd::act::effective_activations(bfi_gguf::TYPE_Q1_0, &x, 384);
    let xt_seen = cpu.upload_f32(&[1, 384], &x_seen).unwrap();
    let y_gpu = gpu.matmul_q(&w, &xt_seen).unwrap();
    let err = max_rel_err(y_gpu.as_f32().unwrap(), y_cpu.as_f32().unwrap());
    assert!(err <= 1e-3, "GPU vs CPU Q1_0 rel err {err}");
    // Raw f32 activations, as the GPU gets them in production.
    let y_gpu_raw = gpu.matmul_q(&w, &xt).unwrap();
    let (cpu_out, raw) = (y_cpu.as_f32().unwrap(), y_gpu_raw.as_f32().unwrap());
    assert_cpu_within_activation_bound(cpu_out, raw, &bytes, &x);
}
