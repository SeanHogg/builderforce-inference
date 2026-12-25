//! Tests of [`super`]: hand-computed values, the update written out in scalar loops, and
//! the same bits however a sequence is cut into calls.

use super::*;
use bfi_gguf::synthetic_floats;

fn f32s(shape: &[usize], data: Vec<f32>) -> Tensor {
    Tensor::f32(shape.to_vec(), data)
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 1e-4 * (1.0 + w.abs()), "{what}[{i}]: {g} != {w}");
    }
}

/// `x` (`[n, channels]`) through the conv in calls of `lens` tokens (repeated to `n`), and
/// the history it leaves.
fn conv(x: &Tensor, kernel: &Tensor, lens: &[usize]) -> (Vec<f32>, Option<Tensor>) {
    let (n, channels, k_len) = (x.shape[0], x.shape[1], kernel.shape[0]);
    let (mut out, mut history, mut at) = (Vec::new(), None, 0);
    for &len in lens.iter().cycle() {
        let to = (at + len).min(n);
        let rows = f32s(&[to - at, channels], x.as_f32().unwrap()[at * channels..to * channels].to_vec());
        out.extend_from_slice(conv1d_causal(rows, kernel, &mut history).unwrap().as_f32().unwrap());
        at = to;
        let held = at.min(k_len - 1);
        assert_eq!(history.as_ref().map(|h| h.shape.clone()), (held > 0).then(|| vec![held, channels]));
        if at == n {
            break;
        }
    }
    (out, history)
}

#[test]
fn regression_the_conv_kernel_starts_at_the_oldest_row() {
    // regression: kernel[0] multiplied the current token, so every kernel ran reversed.
    // In ggml it multiplies the oldest row: an impulse comes out as the kernel backwards.
    let x = f32s(&[4, 1], vec![1.0, 0.0, 0.0, 0.0]);
    let kernel = f32s(&[4, 1], vec![1.0, 2.0, 3.0, 4.0]);
    for lens in [&[4][..], &[1]] {
        assert_eq!(conv(&x, &kernel, lens).0, [4.0, 3.0, 2.0, 1.0], "calls of {lens:?}");
    }
}

#[test]
fn conv_reads_each_channels_own_kernel() {
    // Channel 0: x = 1, 2, 3 under [1, 10]; channel 1: x = 4, 5, 6 under [100, 1000].
    let x = f32s(&[3, 2], vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let own = f32s(&[2, 2], vec![1.0, 100.0, 10.0, 1000.0]);
    // One kernel for both channels, longer than the sequence.
    let long = f32s(&[4, 2], vec![9.0, 9.0, 100.0, 100.0, 10.0, 10.0, 1.0, 1.0]);
    for lens in [&[3][..], &[1], &[2, 1]] {
        assert_eq!(conv(&x, &own, lens).0, [10.0, 4000.0, 21.0, 5400.0, 32.0, 6500.0], "calls of {lens:?}");
        assert_eq!(conv(&x, &long, lens).0, [1.0, 4.0, 12.0, 45.0, 123.0, 456.0], "calls of {lens:?}");
    }
}

#[test]
fn regression_the_conv_keeps_kernel_minus_one_rows_however_it_is_called() {
    // regression: a call saw only its own rows, then recomputed the held ones. Now a call
    // computes its own rows behind the history, a decode step in place; both must give the
    // prefill's bits and leave its history. Channels below, at and across the step's chunks.
    for (k_len, channels) in [(1, 5), (2, 64), (4, 16), (4, 150)] {
        let kernel = f32s(&[k_len, channels], synthetic_floats(k_len * channels, 8));
        for n in [2usize, 3, 4, 7, 40] {
            let x = f32s(&[n, channels], synthetic_floats(n * channels, 1));
            let run = |lens: &[usize]| {
                let (out, history) = conv(&x, &kernel, lens);
                (bits(&out), history.map(|h| bits(h.as_f32().unwrap())))
            };
            let whole = run(&[n]);
            for lens in [&[1][..], &[2], &[1, 3, 5], &[6, 1]] {
                assert_eq!(run(lens), whole, "n={n} kernel {k_len}x{channels} calls of {lens:?}");
            }
        }
    }
}

#[test]
fn regression_a_decode_step_reuses_the_convs_buffers() {
    // regression: every step copied the history, the window and the new history.
    let kernel = f32s(&[4, 100], synthetic_floats(400, 8));
    let mut history = Some(f32s(&[3, 100], synthetic_floats(300, 2)));
    let x = f32s(&[1, 100], synthetic_floats(100, 1));
    let buffers = |x: &Tensor, h: &Option<Tensor>| (x.as_f32().unwrap().as_ptr(), h.as_ref().unwrap().as_f32().unwrap().as_ptr());
    let before = buffers(&x, &history);
    let y = conv1d_causal(x, &kernel, &mut history).unwrap();
    assert_eq!(buffers(&y, &history), before);
}

#[test]
fn the_conv_refuses_shapes_that_disagree() {
    let zeros = |shape: &[usize]| f32s(shape, vec![0.0; shape.iter().product()]);
    let run = |kernel: &[usize], held: &[usize]| conv1d_causal(zeros(&[1, 4]), &zeros(kernel), &mut Some(zeros(held))).is_ok();
    assert!(run(&[3, 4], &[2, 4]) && run(&[3, 4], &[1, 4]));
    assert!(!run(&[3, 2], &[2, 4]), "kernel channels");
    assert!(!run(&[0, 4], &[0, 4]), "empty kernel");
    assert!(!run(&[12], &[2, 4]) && !run(&[3, 1, 4], &[2, 4]), "kernel rank");
    assert!(!run(&[3, 4], &[3, 4]) && !run(&[3, 4], &[2, 3]), "history");
}

#[test]
fn regression_the_gated_delta_step_corrects_its_error_and_decays_by_exp() {
    // regression: the state decayed by sigmoid(g) and added k·v·beta, without subtracting
    // what it already predicted for k, and the output lacked the 1/√d.
    let row = |data: [f32; 2]| f32s(&[1, 1, 2], data.to_vec());
    let one = |x: f32| f32s(&[1, 1], vec![x]);
    let mut state = f32s(&[1, 2, 2], vec![0.0; 4]);
    let mut step = |q, k, v, g, beta| {
        let p = GatedDeltaParams { q: &row(q), k: &row(k), v: &row(v), g: &one(g), beta: &one(beta), state: &mut state };
        gated_delta_step(p).unwrap().as_f32().unwrap().to_vec()
    };
    let r = 2f32.sqrt().recip();
    // M = 0: delta = v / 2 = [1, 2] on k = [1, 0], so M = [[1, 0], [2, 0]] and M·q = [1, 2].
    assert_close(&step([1.0, 1.0], [1.0, 0.0], [2.0, 4.0], 0.0, 0.5), &[r, 2.0 * r], "token 0");
    // Halved: [[0.5, 0], [1, 0]]; M·k = [0.5, 1]; delta = [2, 0]; M = [[2.5, 2], [1, 0]].
    assert_close(&step([2.0, -1.0], [1.0, 1.0], [2.5, 1.0], 0.5f32.ln(), 1.0), &[3.0 * r, 2.0 * r], "token 1");
    assert_close(state.as_f32().unwrap(), &[2.5, 2.0, 1.0, 0.0], "state");
}

#[test]
fn regression_the_gated_delta_decay_is_the_shared_exp_bit_for_bit() {
    // regression: the decay called the platform's exp, so a state's bits depended on the libm.
    // With k = 0 the step only decays the state, from 1 here.
    for g in synthetic_floats(500, 9).iter().map(|v| -4.0 * v.abs()) {
        let one = |x: f32| f32s(&[1, 1, 1], vec![x]);
        let mut state = one(1.0);
        let p = GatedDeltaParams { q: &one(1.0), k: &one(0.0), v: &one(1.0), g: &one(g), beta: &one(1.0), state: &mut state };
        gated_delta_step(p).unwrap();
        assert_eq!(bits(state.as_f32().unwrap()), bits(&[exp(g)]), "exp({g})");
    }
}

/// Inputs shaped as a layer makes them: q/k near unit length, g ≤ 0, beta in `0..=1`.
struct Net {
    t: usize,
    hk: usize,
    hv: usize,
    d: usize,
    /// q, k, v, g, beta.
    inputs: [Vec<f32>; 5],
    state: Vec<f32>,
}

impl Net {
    fn new(t: usize, hk: usize, hv: usize, d: usize) -> Self {
        let unit = (d as f32).sqrt().recip();
        let scaled = |n: usize, seed, f: &dyn Fn(f32) -> f32| synthetic_floats(n, seed).into_iter().map(f).collect::<Vec<_>>();
        let inputs = [
            scaled(t * hk * d, 1, &|x| x.clamp(-1.0, 1.0) * unit),
            scaled(t * hk * d, 2, &|x| x.clamp(-1.0, 1.0) * unit),
            scaled(t * hv * d, 3, &|x| x),
            scaled(t * hv, 4, &|x| -x.abs()),
            scaled(t * hv, 5, &|x| x.abs().min(1.0)),
        ];
        Net { t, hk, hv, d, inputs, state: synthetic_floats(hv * d * d, 6) }
    }

    /// The outputs and the final state, in calls of `lens` tokens.
    fn run(&self, lens: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let &Net { hk, hv, d, .. } = self;
        let mut state = f32s(&[hv, d, d], self.state.clone());
        let (mut out, mut at) = (Vec::new(), 0);
        for &n in lens {
            let dims: [&[usize]; 5] = [&[n, hk, d], &[n, hk, d], &[n, hv, d], &[n, hv], &[n, hv]];
            let part = |i: usize| {
                let per: usize = dims[i][1..].iter().product();
                f32s(dims[i], self.inputs[i][at * per..(at + n) * per].to_vec())
            };
            let p = GatedDeltaParams { q: &part(0), k: &part(1), v: &part(2), g: &part(3), beta: &part(4), state: &mut state };
            let got = gated_delta_step(p).unwrap();
            assert_eq!(got.shape, [n, hv, d]);
            out.extend_from_slice(got.as_f32().unwrap());
            at += n;
        }
        assert_eq!(at, self.t);
        (out, state.as_f32().unwrap().to_vec())
    }

    /// The update written out one element at a time.
    fn reference(&self) -> (Vec<f32>, Vec<f32>) {
        let &Net { t: n, hk, hv, d, .. } = self;
        let [q, k, v, g, beta] = &self.inputs;
        let (mut out, mut m) = (vec![0.0f32; n * hv * d], self.state.clone());
        for (t, h, j) in (0..n).flat_map(|t| (0..hv).flat_map(move |h| (0..d).map(move |j| (t, h, j)))) {
            let (at, qk) = (t * hv + h, (t * hk + h % hk) * d);
            let row = &mut m[(h * d + j) * d..(h * d + j + 1) * d];
            let mut predicted = 0.0;
            for i in 0..d {
                row[i] *= g[at].exp();
                predicted += row[i] * k[qk + i];
            }
            for i in 0..d {
                row[i] += (v[at * d + j] - predicted) * beta[at] * k[qk + i];
                out[at * d + j] += row[i] * q[qk + i] / (d as f32).sqrt();
            }
        }
        (out, m)
    }
}

#[test]
fn every_v_head_steps_its_own_state_with_its_tiled_qk_head() {
    for (hk, hv, d) in [(1, 1, 4), (2, 4, 4), (2, 2, 32), (3, 6, 7)] {
        let net = Net::new(5, hk, hv, d);
        let ((out, state), (want, want_state)) = (net.run(&[5]), net.reference());
        assert_close(&out, &want, &format!("{hk}/{hv}x{d} out"));
        assert_close(&state, &want_state, &format!("{hk}/{hv}x{d} state"));
    }
}

#[test]
fn regression_every_split_of_a_gated_delta_sequence_keeps_the_bits() {
    // 40 tokens run on the prefill pool, single ones on the decode team.
    let net = Net::new(40, 2, 4, 32);
    let whole = net.run(&[40]);
    for lens in [vec![1; 40], vec![3, 37], vec![17, 1, 22]] {
        let cut = net.run(&lens);
        assert_eq!((bits(&cut.0), bits(&cut.1)), (bits(&whole.0), bits(&whole.1)), "calls of {lens:?}");
    }
}

#[test]
fn gated_delta_refuses_shapes_that_disagree() {
    let run = |k: [usize; 3], v: [usize; 3], g: usize, state: [usize; 3]| {
        let zeros = |shape: &[usize]| f32s(shape, vec![0.0; shape.iter().product()]);
        let (q, k, v, g, beta) = (zeros(&[2, 2, 4]), zeros(&k), zeros(&v), zeros(&[g]), zeros(&[8]));
        gated_delta_step(GatedDeltaParams { q: &q, k: &k, v: &v, g: &g, beta: &beta, state: &mut zeros(&state) })
    };
    assert_eq!(run([2, 2, 4], [2, 4, 4], 8, [4, 4, 4]).unwrap().shape, [2, 4, 4]);
    assert!(run([2, 1, 4], [2, 4, 4], 8, [4, 4, 4]).is_err(), "K heads");
    assert!(run([2, 2, 4], [2, 3, 4], 8, [3, 4, 4]).is_err(), "3 V heads over 2");
    assert!(run([2, 2, 4], [2, 4, 4], 1, [4, 4, 4]).is_err(), "one gate for all");
    assert!(run([2, 2, 4], [2, 4, 4], 8, [2, 4, 4]).is_err(), "state heads");
}
