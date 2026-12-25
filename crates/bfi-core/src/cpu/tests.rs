//! CpuBackend op tests.

use super::*;
use crate::{
    select_backend, select_backend_from, Backend, DType, RopeParams, Storage, Tensor,
};

fn cpu() -> CpuBackend {
    CpuBackend
}

fn rope_params(n_rot: usize) -> RopeParams {
    RopeParams {
        n_dims: n_rot,
        n_ctx: 128,
        freq_base: 10_000.0,
        freq_scale: 1.0,
        ext_factor: 0.0,
        attn_factor: 1.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        n_rot,
        sections: None,
        neox: false,
    }
}

fn l2(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

#[test]
fn rms_norm_ones() {
    let x = Tensor::f32(vec![2, 3], vec![1.0; 6]);
    let w = Tensor::f32(vec![3], vec![1.0; 3]);
    let y = cpu().rms_norm(&x, &w, 0.0).unwrap();
    for v in y.as_f32().unwrap() {
        assert!((v - 1.0).abs() < 1e-5, "{v}");
    }
}

#[test]
fn matmul_f32_identity() {
    let w = Tensor::f32(
        vec![3, 3],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    );
    let x = Tensor::f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let y = cpu().matmul_q(&w, &x).unwrap();
    assert_eq!(y.shape, vec![2, 3]);
    assert_eq!(y.as_f32().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn matmul_pq2_0_finite() {
    let row = [0.5f32; 128];
    let mut bytes = vec![0u8; 34];
    bfi_gguf::quantize_row_pq2_0(&row, &mut bytes);
    let w = Tensor {
        shape: vec![1, 128],
        dtype: DType::PQ2_0,
        storage: Storage::Quant {
            ggml_id: bfi_gguf::TYPE_PQ2_0,
            pin: crate::Pin::NONE,
            bytes,
        },
    };
    let x = Tensor::f32(vec![1, 128], vec![1.0; 128]);
    let y = cpu().matmul_q(&w, &x).unwrap();
    let v = y.as_f32().unwrap();
    assert_eq!(v.len(), 1);
    assert!(v[0].is_finite(), "{}", v[0]);
}

#[test]
fn matmul_ptq1_0_finite() {
    // Zero qs/qh + f16 d=2.0 (0x4000) dequantizes to -2.0 per elem.
    let mut bytes = vec![0u8; 28];
    bytes[26..28].copy_from_slice(&0x4000u16.to_le_bytes());
    let w = cpu()
        .upload_quant(&[1, 128], DType::PTQ1_0, &bytes)
        .unwrap();
    let x = Tensor::f32(vec![1, 128], vec![1.0; 128]);
    let y = cpu().matmul_q(&w, &x).unwrap();
    let v = y.as_f32().unwrap();
    assert_eq!(v.len(), 1);
    assert!(v[0].is_finite(), "{}", v[0]);
    assert!((v[0] + 256.0).abs() < 1e-2, "{}", v[0]);
}

#[test]
fn alloc_f32_is_zeros_with_shape() {
    let t = cpu().alloc(&[2, 4], DType::F32).unwrap();
    assert_eq!(t.shape, vec![2, 4]);
    assert_eq!(t.dtype, DType::F32);
    assert_eq!(t.as_f32().unwrap(), &[0.0; 8]);
}

#[test]
fn rope_preserves_l2() {
    let data = vec![3.0, 4.0, 1.0, -2.0];
    let mut x = Tensor::f32(vec![1, 1, 4], data.clone());
    let before = l2(&data);
    cpu().rope(&mut x, &[5], &rope_params(4)).unwrap();
    let after = l2(x.as_f32().unwrap());
    assert!((before - after).abs() < 1e-5, "{before} vs {after}");
}

#[test]
fn softmax_zeros() {
    let mut x = Tensor::f32(vec![2], vec![0.0, 0.0]);
    cpu().softmax_inplace(&mut x).unwrap();
    let y = x.as_f32().unwrap();
    assert!((y[0] - 0.5).abs() < 1e-6);
    assert!((y[1] - 0.5).abs() < 1e-6);
    let z = cpu()
        .softmax(&Tensor::f32(vec![2], vec![0.0, 0.0]))
        .unwrap();
    assert!((z.as_f32().unwrap()[0] - 0.5).abs() < 1e-6);
}

#[test]
fn silu_zero_and_one() {
    let y = cpu()
        .silu(&Tensor::f32(vec![3], vec![0.0, 1.0, -1.0]))
        .unwrap();
    let v = y.as_f32().unwrap();
    assert!((v[0] - 0.0).abs() < 1e-6);
    // silu(x) = x / (1 + exp(-x))
    let s1 = 1.0 / (1.0 + (-1.0f32).exp());
    assert!((v[1] - s1).abs() < 1e-6);
    let sm1 = -1.0 / (1.0 + (1.0f32).exp());
    assert!((v[2] - sm1).abs() < 1e-6);
    let gate = Tensor::f32(vec![2], vec![1.0, 0.0]);
    let up = Tensor::f32(vec![2], vec![2.0, 3.0]);
    let sw = cpu().swiglu(&gate, &up).unwrap();
    let sv = sw.as_f32().unwrap();
    assert!((sv[0] - s1 * 2.0).abs() < 1e-6);
    assert!((sv[1] - 0.0).abs() < 1e-6);
}

#[test]
fn attention_t1_eq_v() {
    let q = Tensor::f32(vec![1, 1, 2], vec![1.0, 0.0]);
    let k = Tensor::f32(vec![1, 1, 2], vec![0.0, 1.0]);
    let v = Tensor::f32(vec![1, 1, 2], vec![7.0, 9.0]);
    let o = cpu().attention(&q, &k, &v, true).unwrap();
    assert_eq!(o.as_f32().unwrap(), &[7.0, 9.0]);
}

#[test]
fn add_mul_get_rows_smoke() {
    let b = cpu();
    let a = Tensor::f32(vec![2], vec![1.0, 2.0]);
    let c = Tensor::f32(vec![2], vec![3.0, 4.0]);
    let sum = b.add(&a, &c).unwrap();
    assert_eq!(sum.as_f32().unwrap(), &[4.0, 6.0]);
    let prod = b.mul(&a, &c).unwrap();
    assert_eq!(prod.as_f32().unwrap(), &[3.0, 8.0]);
    let w = Tensor::f32(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let rows = b.get_rows(&w, &[2, 0]).unwrap();
    assert_eq!(rows.shape, vec![2, 2]);
    assert_eq!(rows.as_f32().unwrap(), &[5.0, 6.0, 1.0, 2.0]);
}

#[test]
fn select_backend_is_cpu() {
    // Explicit CPU override always lands on CPU, even when a GPU feature
    // compiled and a device is present.
    assert_eq!(select_backend_from(Some("cpu")).unwrap().name(), "cpu");
    let gpu_present = [
        crate::backend::DeviceKind::Cuda,
        crate::backend::DeviceKind::Rocm,
        crate::backend::DeviceKind::Metal,
        crate::backend::DeviceKind::Vulkan,
    ]
    .into_iter()
    .any(crate::backend::device_available);
    if !gpu_present {
        assert_eq!(select_backend().name(), "cpu");
        assert!(select_backend_from(Some("cuda")).is_err(), "a GPU that is not there is refused");
    }
}

#[test]
fn upload_matches_upload_f32() {
    let b = cpu();
    let via_alias = b.upload(&[2], &[1.5, -0.5]).unwrap();
    let via_named = b.upload_f32(&[2], &[1.5, -0.5]).unwrap();
    assert_eq!(via_alias.as_f32().unwrap(), via_named.as_f32().unwrap());
    assert_eq!(via_alias.shape, vec![2]);
}

#[test]
fn dtype_ggml_roundtrip() {
    for id in [
        bfi_gguf::TYPE_F32,
        bfi_gguf::TYPE_F16,
        bfi_gguf::TYPE_BF16,
        bfi_gguf::TYPE_Q4_0,
        bfi_gguf::TYPE_Q8_0,
        bfi_gguf::TYPE_Q4_K,
        bfi_gguf::TYPE_Q5_K,
        bfi_gguf::TYPE_Q6_K,
        bfi_gguf::TYPE_PQ2_0,
        bfi_gguf::TYPE_PTQ1_0,
        bfi_gguf::TYPE_Q1_0,
    ] {
        let dt = DType::from_ggml(id).unwrap();
        assert_eq!(dt.ggml_id(), id);
    }
    assert!(DType::from_ggml(99).is_none());
}

#[test]
fn rope_multi_none_matches_rope() {
    let data = vec![0.5, -1.25, 2.0, 0.25];
    let mut a = Tensor::f32(vec![1, 1, 4], data.clone());
    let mut b = Tensor::f32(vec![1, 1, 4], data);
    let p = rope_params(4);
    cpu().rope(&mut a, &[3], &p).unwrap();
    cpu().rope_multi(&mut b, &[3], &p).unwrap();
    let aa = a.as_f32().unwrap();
    let bb = b.as_f32().unwrap();
    for (x, y) in aa.iter().zip(bb) {
        assert!((x - y).abs() < 1e-6);
    }
}

#[test]
fn rope_neox_pairs_i_with_i_plus_half() {
    // pos 0 is the identity; pos 1 rotates (x[0], x[2]) and (x[1], x[3]).
    let data = vec![1.0, 0.0, 0.0, 0.0];
    let mut p = rope_params(4);
    p.neox = true;
    let mut a = Tensor::f32(vec![1, 1, 4], data.clone());
    cpu().rope(&mut a, &[0], &p).unwrap();
    assert_eq!(a.as_f32().unwrap(), &data[..]);
    let mut b = Tensor::f32(vec![1, 1, 4], data);
    cpu().rope(&mut b, &[1], &p).unwrap();
    let v = b.as_f32().unwrap();
    assert!((v[0] - 1f32.cos()).abs() < 1e-6, "{v:?}");
    assert!((v[2] - 1f32.sin()).abs() < 1e-6, "{v:?}");
    assert!(v[1].abs() < 1e-6 && v[3].abs() < 1e-6, "{v:?}");
    assert!((l2(v) - 1.0).abs() < 1e-5);
}

#[test]
fn regression_an_upload_of_owned_data_keeps_the_buffer() {
    // regression: a loader decoded a tensor into a Vec and `upload_f32` copied it, so every
    // F32 weight was written twice and held twice for a moment.
    for n in [64, 4096, 262_144] {
        let data = bfi_gguf::synthetic_floats(n, 3);
        let (at, copy) = (data.as_ptr(), data.clone());
        let t = cpu().upload_f32_vec(&[n / 32, 32], data).unwrap();
        assert_eq!((t.shape.as_slice(), t.as_f32().unwrap()), (&[n / 32, 32][..], &copy[..]));
        assert_eq!(t.as_f32().unwrap().as_ptr(), at, "n={n}: the same buffer");
    }
    assert!(cpu().upload_f32_vec(&[3], vec![0.0; 4]).is_err());
}
