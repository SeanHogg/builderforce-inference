//! The choice of experts and their weights.

use bfi_core::CpuBackend;

use super::*;

fn spec(n_expert: usize, n_used: usize) -> MoeSpec {
    MoeSpec {
        n_expert,
        n_used,
        gating: Gating::Sigmoid,
        normalise: false,
        scale: 0.0,
        bias: false,
        n_shared: 0,
        n_dense_lead: 0,
        n_ff_exp: 1,
    }
}

#[test]
fn the_best_experts_come_first_and_equal_ones_by_index() {
    let two_rows = [0.1, 0.4, 0.4, 0.3, 0.4, 0.2, 0.2, 0.2, 0.2, 0.2];
    let got = choose(&spec(5, 3), &two_rows, None);
    assert_eq!(got.experts, [1, 2, 4, 0, 1, 2]);
    assert_eq!(got.weights, [0.4, 0.4, 0.4, 0.2, 0.2, 0.2]);
    assert_eq!(choose(&spec(5, 5), &two_rows, None).experts[..5], [1, 2, 4, 3, 0], "every expert used");
}

#[test]
fn the_partial_selection_agrees_with_a_full_sort() {
    let (n, k) = (64, 8);
    // Few distinct values, so that many are equal.
    let probs: Vec<f32> = (0..n * 9).map(|i| ((i * 7919) % 13) as f32 / 13.0).collect();
    let got = choose(&spec(n, k), &probs, None);
    for (row, chosen) in probs.chunks(n).zip(got.experts.chunks(k)) {
        let mut all: Vec<u32> = (0..n as u32).collect();
        // A stable sort keeps equal ones by index.
        all.sort_by(|a, b| row[*b as usize].total_cmp(&row[*a as usize]));
        assert_eq!(chosen, &all[..k]);
    }
}

#[test]
fn the_bias_changes_the_choice_and_not_the_weights() {
    let probs = [0.9, 0.5, 0.3, 0.1];
    let without = choose(&spec(4, 2), &probs, None);
    assert_eq!((without.experts, without.weights), (vec![0, 1], vec![0.9, 0.5]));
    let with = choose(&spec(4, 2), &probs, Some(&[-0.5, -0.4, 0.0, 0.4]));
    // 0.4, 0.1, 0.3, 0.5
    assert_eq!((with.experts, with.weights), (vec![3, 0], vec![0.1, 0.9]));
}

#[test]
fn chosen_weights_are_normalised_by_their_sum_clamped_below() {
    let normalised = MoeSpec { normalise: true, ..spec(3, 2) };
    assert_eq!(choose(&normalised, &[0.25, 0.5, 0.125], None).weights, [0.5 / 0.75, 0.25 / 0.75]);
    let least = 2f32.powi(-14);
    assert_eq!(MIN_WEIGHT_SUM, least, "6.103515625e-5");
    let tiny = 2f32.powi(-16);
    assert_eq!(choose(&normalised, &[tiny, 0.0, 0.0], None).weights, [tiny / least, 0.0]);
    assert_eq!(choose(&normalised, &[0.0; 3], None).weights, [0.0, 0.0], "not a division by zero");
}

#[test]
fn a_scale_of_0_or_1_leaves_the_weights_and_another_multiplies_them() {
    let weights = |scale, normalise| choose(&MoeSpec { scale, normalise, ..spec(3, 2) }, &[0.25, 0.5, 0.125], None).weights;
    assert_eq!(weights(0.0, false), [0.5, 0.25]);
    assert_eq!(weights(1.0, false), [0.5, 0.25]);
    assert_eq!(weights(2.5, false), [1.25, 0.625]);
    assert_eq!(weights(2.0, true), [2.0 * (0.5 / 0.75), 2.0 * (0.25 / 0.75)], "after the normalisation");
}

/// Two experts over rows of two values: the logits are the row's own values.
fn identity_router(spec: &MoeSpec, bias: &[f32]) -> Router {
    let get = |name: &str| {
        Ok(match name {
            "blk.4.ffn_gate_inp.weight" => tutil::f32_tensor(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            "blk.4.exp_probs_b.bias" => tutil::f32_tensor(vec![bias.len()], bias.to_vec()),
            other => panic!("{other}"),
        })
    };
    Router::load(spec, 2, 4, get).unwrap()
}

#[test]
fn a_sigmoid_weighs_each_expert_alone_and_a_softmax_shares_one_out() {
    let h = tutil::f32_tensor(vec![1, 2], vec![0.0, 3f32.ln()]);
    let near = |got: &[f32], want: [f32; 2]| assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-5), "{got:?} is not {want:?}");
    let sigmoid = MoeSpec { bias: true, ..spec(2, 2) };
    // By its probability expert 1 is first; the bias puts expert 0 there.
    let got = identity_router(&sigmoid, &[1.0, 0.0]).route(&CpuBackend, &sigmoid, &h).unwrap();
    assert_eq!(got.experts, [0, 1]);
    near(&got.weights, [0.5, 0.75]);
    let softmax = MoeSpec { gating: Gating::Softmax, ..spec(2, 2) };
    let got = identity_router(&softmax, &[]).route(&CpuBackend, &softmax, &h).unwrap();
    assert_eq!(got.experts, [1, 0]);
    near(&got.weights, [0.75, 0.25]);
}

#[test]
fn a_router_of_another_shape_is_refused_by_name() {
    let load = |n_out: usize, n_bias: usize| {
        let spec = MoeSpec { bias: true, ..spec(3, 2) };
        let get = |name: &str| {
            let shape = if name.ends_with(".bias") { vec![n_bias] } else { vec![n_out, 2] };
            Ok(tutil::zeros_f32(shape))
        };
        Router::load(&spec, 2, 1, get).map(|_| ()).map_err(|e| e.to_string())
    };
    load(3, 3).unwrap();
    assert!(load(4, 3).unwrap_err().starts_with("blk.1.ffn_gate_inp shape [4, 2]"));
    assert_eq!(load(3, 2).unwrap_err(), "blk.1.exp_probs_b.bias shape [2] != [3]");
}
