//! Tests of [`super`]: the layer written out in scalar loops, and the conv's history.

use super::*;
use crate::test_fixtures::{one_layer_state, pattern};
use bfi_core::CpuBackend;

const N_EMBD: usize = 8;
const DIMS: DeltaDims = DeltaDims { k_heads: 2, v_heads: 4, head_dim: 4, kernel: 3 };
const EPS: f32 = 1e-6;

/// `shape` of varied values in `-0.5..=0.5`, times `scale`.
fn varied(shape: Vec<usize>, seed: usize, scale: f32) -> Tensor {
    let n = shape.iter().product();
    tutil::f32_tensor(shape, pattern(n, seed).into_iter().map(|v| v * scale).collect())
}

fn layer() -> DeltaAttn {
    let projection = |out: usize, seed| varied(vec![out, N_EMBD], seed, 2.0);
    DeltaAttn {
        dims: DIMS,
        qkv_z: Projections::separate([projection(DIMS.channels(), 1), projection(DIMS.v_out(), 2)]),
        beta_alpha: Projections::separate([projection(4, 3), projection(4, 4)]),
        conv: varied(vec![DIMS.channels(), DIMS.kernel], 5, 2.0),
        dt_bias: varied(vec![4], 6, 1.0),
        a: tutil::f32_tensor(vec![4], vec![-0.5, -1.0, -1.5, -2.0]),
        norm: varied(vec![4], 7, 2.0),
        out: tutil::zeros_f32(vec![N_EMBD, DIMS.v_out()]),
    }
}

/// `layer`'s output for `t` rows `h`, one scalar at a time.
fn reference(layer: &DeltaAttn, h: &[f32], t: usize) -> Vec<f32> {
    let DeltaDims { k_heads, v_heads, head_dim: d, kernel } = DIMS;
    let f = |x: &Tensor| tutil::as_f32(x).unwrap().to_vec();
    // Each row of h through a projection: `[t][out]`.
    let project = |w: &Tensor| -> Vec<Vec<f32>> {
        let w = f(w);
        h.chunks(N_EMBD).map(|h| w.chunks(N_EMBD).map(|w| w.iter().zip(h).map(|(a, b)| a * b).sum()).collect()).collect()
    };
    let mut projected = layer.qkv_z.weights().chain(layer.beta_alpha.weights()).map(project);
    let [qkv, z, beta, alpha] = [(); 4].map(|_| projected.next().unwrap());
    let (conv, dt, a, norm) = (f(&layer.conv), f(&layer.dt_bias), f(&layer.a), f(&layer.norm));
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let silu = |x: f32| x * sigmoid(x);

    let mut memory = vec![vec![vec![0.0f32; d]; d]; v_heads];
    let mut out = Vec::new();
    for t in 0..t {
        let mixed: Vec<f32> = (0..DIMS.channels())
            .map(|c| {
                // Entry 0 weighs the row `kernel - 1` back, the last one row t.
                let window = (0..kernel).filter(|k| t + k + 1 >= kernel);
                silu(window.map(|k| conv[c * kernel + k] * qkv[t + k + 1 - kernel][c]).sum())
            })
            .collect();
        let unit = |x: &[f32]| -> Vec<f32> {
            let len = (x.iter().map(|v| v * v).sum::<f32>() + EPS).sqrt();
            x.iter().map(|v| v / len).collect()
        };
        for (head, m) in memory.iter_mut().enumerate() {
            let at = (head % k_heads) * d;
            let (q, k) = (unit(&mixed[at..at + d]), unit(&mixed[k_heads * d + at..k_heads * d + at + d]));
            let v = &mixed[(2 * k_heads + head) * d..(2 * k_heads + head + 1) * d];
            let decay = ((1.0 + (alpha[t][head] + dt[head]).exp()).ln() * a[head]).exp();
            let mut y = vec![0.0f32; d];
            for j in 0..d {
                let predicted: f32 = (0..d).map(|i| m[j][i] * decay * k[i]).sum();
                for i in 0..d {
                    m[j][i] = m[j][i] * decay + (v[j] - predicted) * sigmoid(beta[t][head]) * k[i];
                    y[j] += m[j][i] * q[i] / (d as f32).sqrt();
                }
            }
            let rms = (y.iter().map(|v| v * v).sum::<f32>() / d as f32 + EPS).sqrt();
            out.extend((0..d).map(|j| y[j] / rms * norm[j] * silu(z[t][head * d + j])));
        }
    }
    out
}

#[test]
fn regression_a_delta_layer_computes_llama_cpps_gated_delta_attention() {
    // regression: the layer had no SiLU after the conv, no `ssm_dt` bias, `ssm_a` factor,
    // separate head counts, `ssm_norm` or z gate, and took beta and g from other tensors.
    let (layer, t) = (layer(), 6);
    let h = varied(vec![t, N_EMBD], 9, 2.0);
    let want = reference(&layer, tutil::as_f32(&h).unwrap(), t);
    for lens in [&[6][..], &[1, 1, 1, 1, 1, 1], &[4, 2]] {
        let mut state = one_layer_state(1, 4, DIMS.state_shape());
        let (mut got, mut at) = (Vec::new(), 0);
        for &n in lens {
            let y = layer.forward(&CpuBackend, &tutil::rows(&h, at..at + n).unwrap(), EPS, &mut state, 0).unwrap();
            assert_eq!(y.shape, [n, DIMS.v_out()]);
            got.extend_from_slice(tutil::as_f32(&y).unwrap());
            at += n;
        }
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-3 * (1.0 + w.abs()), "calls of {lens:?} [{i}]: {g} != {w}");
        }
    }
}

#[test]
fn regression_the_conv_keeps_kernel_minus_one_rows_however_it_is_called() {
    // The conv step alone, at lengths below and above the kernel, for a shared and a
    // per-channel kernel; the history never grows past kernel - 1 rows.
    let (k, channels) = (4, 16);
    for kernel in [varied(vec![k], 7, 1.0), varied(vec![channels, k], 8, 1.0)] {
        for n in [2usize, 3, 4, 7, 40] {
            let x = varied(vec![n, channels], 1, 1.0);
            let run = |lens: &[usize]| {
                let (mut out, mut history, mut at) = (Vec::new(), None, 0);
                for &len in lens.iter().cycle() {
                    let to = (at + len).min(n);
                    let mixed = causal_conv(&CpuBackend, &kernel, tutil::rows(&x, at..to).unwrap(), &mut history).unwrap();
                    out.extend(tutil::as_f32(&mixed).unwrap().iter().map(|v| v.to_bits()));
                    at = to;
                    assert_eq!(history.as_ref().map(|h| h.shape.clone()), Some(vec![at.min(k - 1), channels]));
                    if at == n {
                        return out;
                    }
                }
                unreachable!("every call takes a token")
            };
            let whole = run(&[n]);
            for lens in [&[1][..], &[2], &[1, 3, 5], &[6, 1]] {
                assert_eq!(run(lens), whole, "n={n} kernel {:?} calls of {lens:?}", kernel.shape);
            }
        }
    }
}

#[test]
fn the_ssm_keys_are_required_and_must_agree() {
    let parse = |edit: &[(&str, u32)]| {
        let mut meta = std::collections::BTreeMap::from([("general.architecture".to_string(), bfi_gguf::MetaValue::String(ARCH_NAME.into()))]);
        let keys = [("group_count", 2), ("time_step_rank", 4), ("state_size", 4), ("conv_kernel", 3), ("inner_size", 16)];
        for (key, value) in keys.iter().chain(edit) {
            meta.insert(format!("{ARCH_NAME}.ssm.{key}"), bfi_gguf::MetaValue::U32(*value));
        }
        let bytes = bfi_gguf::writer::write_gguf(&meta, &[]).unwrap();
        DeltaDims::parse(&ModelHeader::from_bytes(&bytes).unwrap())
    };
    assert_eq!(parse(&[]).unwrap(), DIMS);
    assert!(parse(&[("inner_size", 32)]).is_err(), "V heads as wide as K heads");
    assert!(parse(&[("group_count", 3)]).is_err(), "4 V heads over 3");
    assert!(parse(&[("conv_kernel", 0)]).is_err());
}
