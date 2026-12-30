//! One layer over routes its tokens' values pick: token `t` goes to the expert of its axis.

use std::sync::Arc;

use bfi_core::{decode_step_report, CpuBackend};
use bfi_gguf::{synthetic_blocks, TYPE_Q8_0};

use super::super::spec::Gating;
use super::*;

const N_EMBD: usize = 64;
/// No other test has an expert this wide: a decode's timings are kept by the row counts.
const N_FF: usize = 160;
const N_EXPERT: usize = 5;
/// A prompt: longer than a step the decode threads run.
const N_TOKENS: usize = 40;

/// Every expert held, handed out at once.
struct Held(Vec<Arc<Expert>>);

impl ExpertStore for Held {
    fn get(&self, _layer: usize, experts: &[u32]) -> anyhow::Result<Vec<Arc<Expert>>> {
        Ok(experts.iter().map(|&e| Arc::clone(&self.0[e as usize])).collect())
    }

    fn capacity(&self, _layer: usize) -> usize {
        self.0.len()
    }
}

/// The same, but each one is there only when the one before it has run and is dropped.
struct OneByOne(Held);

impl ExpertStore for OneByOne {
    fn get(&self, _layer: usize, _experts: &[u32]) -> anyhow::Result<Vec<Arc<Expert>>> {
        anyhow::bail!("a layer that waits for all of its experts computes nothing meanwhile")
    }

    fn each(&self, layer: usize, experts: &[u32], run: &mut dyn FnMut(Arc<Expert>) -> anyhow::Result<()>) -> anyhow::Result<()> {
        assert!(experts.is_sorted(), "in the order they are added: {experts:?}");
        for expert in self.0.get(layer, experts)? {
            let left = Arc::downgrade(&expert);
            let held = left.strong_count();
            run(expert)?;
            assert_eq!(left.strong_count(), held - 1, "it is dropped before the next is there");
        }
        Ok(())
    }

    fn capacity(&self, layer: usize) -> usize {
        self.0.capacity(layer)
    }
}

fn packed(n_in: usize, n_out: usize, seed: usize) -> Tensor {
    let bytes = synthetic_blocks(TYPE_Q8_0, n_in * n_out / 32, seed as u32).unwrap();
    CpuBackend.upload_quant(&[n_out, n_in], DType::Q8_0, &bytes).unwrap()
}

fn layer(n_used: usize) -> (MoeFfn, Held) {
    let spec = MoeSpec {
        n_expert: N_EXPERT,
        n_used,
        gating: Gating::Softmax,
        normalise: true,
        scale: 0.0,
        bias: false,
        n_shared: 0,
        n_dense_lead: 0,
        n_ff_exp: N_FF,
    };
    let ffn = MoeFfn::load(spec, N_EMBD, 0, "ffn_norm", |name| {
        Ok(match name {
            "blk.0.ffn_norm.weight" => tutil::ones_f32(vec![N_EMBD]),
            _ => {
                let router = (0..N_EXPERT * N_EMBD).map(|i| if i % N_EMBD == i / N_EMBD { 1.0 } else { 0.0 });
                tutil::f32_tensor(vec![N_EXPERT, N_EMBD], router.collect())
            }
        })
    });
    let experts = (0..N_EXPERT).map(|e| 3 * e).map(|seed| {
        Arc::new(Expert { gate: packed(N_EMBD, N_FF, seed), up: packed(N_EMBD, N_FF, seed + 1), down: packed(N_FF, N_EMBD, seed + 2) })
    });
    (ffn.unwrap(), Held(experts.collect()))
}

/// Token 7 alone prefers expert 4, every eighth one expert 2, and the others expert 0.
fn tokens() -> Tensor {
    let axis = |t: usize| if t == 7 { 4 } else if t % 8 == 0 { 2 } else { 0 };
    let rows = (0..N_TOKENS).flat_map(|t| (0..N_EMBD).map(move |i| if i == axis(t) { 3.0 } else { 0.01 * i as f32 / N_EMBD as f32 }));
    tutil::f32_tensor(vec![N_TOKENS, N_EMBD], rows.collect())
}

#[test]
fn an_expert_of_one_row_of_a_prompt_is_not_timed_as_a_decode() {
    let (x, (ffn, experts)) = (tokens(), layer(1));
    let run = |x: &Tensor| -> Vec<u32> {
        let y = ffn.run(&CpuBackend, x, 1e-6, &experts, &mut Vec::new()).unwrap();
        tutil::as_f32(&y).unwrap().iter().map(|v| v.to_bits()).collect()
    };
    let prompt = run(&x);
    let timed: Vec<String> = decode_step_report().into_iter().filter(|line| line.contains(&format!(" {N_FF} rows"))).collect();
    assert!(timed.is_empty(), "{timed:?}");

    let row = |t: usize| tutil::f32_tensor(vec![1, N_EMBD], tutil::as_f32(&x).unwrap()[t * N_EMBD..][..N_EMBD].to_vec());
    let alone: Vec<u32> =(0..N_TOKENS).flat_map(|t| run(&row(t))).collect();
    assert_eq!(prompt, alone, "a token's bits are those of a step of its own");
}

#[test]
fn experts_that_come_one_by_one_give_the_bits_of_all_at_once() {
    let x = tokens();
    for n_used in [1, 3] {
        let (ffn, held) = layer(n_used);
        let run = |experts: &dyn ExpertStore| -> Vec<u32> {
            let y = ffn.run(&CpuBackend, &x, 1e-6, experts, &mut Vec::new()).unwrap();
            tutil::as_f32(&y).unwrap().iter().map(|v| v.to_bits()).collect()
        };
        let want = run(&held);
        assert_eq!(run(&OneByOne(held)), want, "{n_used} used");
    }
}

#[test]
fn a_store_that_runs_too_few_or_too_many_experts_is_an_error() {
    /// Runs the first expert `times` times, whatever is asked for.
    struct Times(Held, usize);
    impl ExpertStore for Times {
        fn get(&self, layer: usize, _experts: &[u32]) -> anyhow::Result<Vec<Arc<Expert>>> {
            self.0.get(layer, &vec![0; self.1])
        }
        fn capacity(&self, layer: usize) -> usize {
            self.0.capacity(layer)
        }
    }
    let x = tokens();
    for (times, why) in [(2, "blk.0: 2 experts instead of 3"), (4, "blk.0: more experts than the 3 asked for")] {
        let (ffn, held) = layer(1);
        let refused = ffn.run(&CpuBackend, &x, 1e-6, &Times(held, times), &mut Vec::new()).unwrap_err();
        assert_eq!(refused.to_string(), why);
    }
}

#[test]
fn no_buffer_grows_with_the_experts_a_token_uses() {
    let x = tokens();
    for n_used in 1..=N_EXPERT {
        let (ffn, experts) = layer(n_used);
        let routes = ffn.router.route(&CpuBackend, &ffn.spec, &x).unwrap();
        assert_eq!(routes.experts.len(), N_TOKENS * n_used);
        let (mut y, mut work) = (tutil::zeros_f32(x.shape.clone()), Work::default());
        // As a prompt: a step of the decode threads keeps no hidden rows of a single token.
        in_step(N_TOKENS, || ffn.run_experts(&CpuBackend, &x, &routes, &experts, &mut y, &mut work)).unwrap();
        // What a dense FFN of these widths needs for the same rows.
        let Work { picked, hidden, out } = work;
        assert!(picked.capacity() <= N_TOKENS * N_EMBD, "{n_used} used: {} picked", picked.capacity());
        assert!(hidden.capacity() <= N_TOKENS * N_FF, "{n_used} used: {} hidden", hidden.capacity());
        assert!(out.capacity() <= N_TOKENS * N_EMBD, "{n_used} used: {} out", out.capacity());
        assert!(out.capacity() > 0, "the experts ran");
    }
}

#[test]
fn a_tokens_weighted_rows_are_added_to_its_own_sum() {
    // Three tokens of two slots: slots 1 and 4 are tokens 0 and 2.
    let mut y = tutil::f32_tensor(vec![3, 2], vec![1.0; 6]);
    let out = tutil::f32_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    add_weighted(&mut y, &out, &[1, 4], &[9.0, 0.5, 9.0, 9.0, 2.0, 9.0], 2).unwrap();
    assert_eq!(tutil::as_f32(&y).unwrap(), [1.5, 2.0, 1.0, 1.0, 7.0, 9.0]);
    let h = tutil::f32_tensor(vec![3, 2], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let picked = pick_rows(&h, &[1, 4], 2, vec![7.0; 9]).unwrap();
    assert_eq!((picked.shape.as_slice(), tutil::as_f32(&picked).unwrap()), (&[2, 2][..], &[0.0, 1.0, 4.0, 5.0][..]));
}
