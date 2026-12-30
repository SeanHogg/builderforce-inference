use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use bfi_core::{Backend, CpuBackend, DType, Tensor};

use super::*;
use crate::arch::Model;
use crate::state::StateLayout;

const VOCAB: usize = 3;

fn state(n_ctx: usize) -> SeqState {
    SeqState::allocate(&layout(n_ctx))
}

fn layout(n_ctx: usize) -> StateLayout {
    StateLayout {
        n_layer: 0,
        n_ctx,
        n_head_kv: 1,
        head_dim: 1,
        kv_values: Default::default(),
        n_recurrent: 0,
        recurrent_shape: [0, 0, 0],
        kv_dtype: DType::F32,
    }
}

/// A decoder whose hidden row is the token id, and whose head scores row `x` as
/// `[x, 2x, 3x]`. Count the layer and head calls separately.
#[derive(Default)]
struct Toy {
    hidden_calls: AtomicUsize,
    head_calls: Arc<AtomicUsize>,
    batched: bool,
}

impl Decoder for Toy {
    fn hidden(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Tensor> {
        let table = tutil::f32_tensor(vec![8, 1], (0..8).map(|i| i as f32).collect());
        let x = embed_step(&CpuBackend, &table, tokens, pos, state.n, 8)?;
        self.hidden_calls.fetch_add(1, Ordering::Relaxed);
        state.n += tokens.len();
        Ok(x)
    }
    fn head(&self, x: &Tensor) -> anyhow::Result<Vec<Logits>> {
        self.head_calls.fetch_add(1, Ordering::Relaxed);
        let rows = tutil::as_f32(x)?;
        Ok(rows.iter().map(|&v| Logits { values: vec![v, 2.0 * v, 3.0 * v] }).collect())
    }
}

impl Model for Toy {
    fn architecture(&self) -> &'static str {
        "toy"
    }
    fn n_layer(&self) -> usize {
        0
    }
    fn n_embd(&self) -> usize {
        1
    }
    fn n_vocab(&self) -> usize {
        VOCAB
    }
    fn n_ctx(&self) -> usize {
        8
    }
    fn n_head(&self) -> usize {
        1
    }
    fn n_head_kv(&self) -> usize {
        1
    }
    fn head_dim(&self) -> usize {
        1
    }
    fn forward(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Logits> {
        forward_last(self, tokens, pos, state)
    }
    fn decoder(&self) -> Option<&dyn Decoder> {
        if self.batched {
            Some(self)
        } else {
            None
        }
    }
    fn state_layout(&self) -> StateLayout {
        layout(self.n_ctx())
    }
}

#[test]
fn regression_prefill_skips_only_a_decoder_head_and_checks_tokens_before_appending() {
    for batched in [true, false] {
        let toy = Toy { batched, ..Toy::default() };
        let heads = toy.head_calls.clone();
        let mut session = crate::Session::try_new(Box::new(toy), 0).unwrap();
        session.prefill(&[1, 2, 0, 1]).unwrap();
        let expected = usize::from(!batched);
        assert_eq!(heads.load(Ordering::Relaxed), expected, "only the fallback runs forward");
        assert_eq!(session.n_past(), 4);

        for tokens in [&[][..], &[1, 3], &[0; 5]] {
            let err = session.prefill(tokens).unwrap_err().to_string();
            assert_eq!(err, session.forward(tokens).unwrap_err().to_string());
            assert_eq!(session.n_past(), 4);
            assert_eq!(heads.load(Ordering::Relaxed), expected);
        }
        assert_eq!(session.forward(&[0, 1, 0, 2]).unwrap(), [2.0, 4.0, 6.0]);
        assert_eq!(session.n_past(), 8);
        assert_eq!(heads.load(Ordering::Relaxed), expected + 1);
    }
}

#[test]
fn regression_forward_and_forward_each_default_to_the_decoder_pass() {
    let toy = Toy { batched: true, ..Toy::default() };
    let mut s = state(8);
    let rows = toy.forward_each(&[1, 2, 5], &[0, 1, 2], &mut s).unwrap();
    assert_eq!(rows.iter().map(|l| l.values.clone()).collect::<Vec<_>>(), [
        vec![1.0, 2.0, 3.0],
        vec![2.0, 4.0, 6.0],
        vec![5.0, 10.0, 15.0]
    ]);
    assert_eq!(s.n, 3);
    assert_eq!(toy.hidden_calls.load(Ordering::Relaxed), 1, "forward_each is ONE batched pass");

    let last = toy.forward(&[4, 6], &[3, 4], &mut s).unwrap();
    assert_eq!(last.values, [6.0, 12.0, 18.0], "forward scores only the last row");
    assert_eq!(s.n, 5);
}

#[test]
fn a_prompt_in_passes_asks_a_decoder_for_the_last_ones_logits_only() {
    let toy = Toy { batched: true, ..Toy::default() };
    let mut s = state(8);
    let forward = |tokens: &[u32], pos: &[i32], state: &mut SeqState| toy.forward(tokens, pos, state);
    let last = crate::in_passes(&toy, &[1, 2, 5, 4, 6], &mut s, 2, |_, _| (), forward).unwrap();
    assert_eq!((last.values, s.n), (vec![6.0, 12.0, 18.0], 5));
    assert_eq!((toy.hidden_calls.load(Ordering::Relaxed), toy.head_calls.load(Ordering::Relaxed)), (3, 1));
}

#[test]
fn without_a_decoder_forward_each_runs_one_forward_per_token() {
    let toy = Toy::default();
    let mut s = state(8);
    let rows = toy.forward_each(&[1, 2, 5], &[0, 1, 2], &mut s).unwrap();
    assert_eq!(rows.iter().map(|l| l.values[0]).collect::<Vec<_>>(), [1.0, 2.0, 5.0]);
    assert_eq!(s.n, 3);
    assert_eq!(toy.hidden_calls.load(Ordering::Relaxed), 3, "one forward per token");
}

#[test]
fn embed_step_keeps_the_forward_errors_and_embeds_the_tokens() {
    let table = tutil::f32_tensor(vec![4, 2], (0..8).map(|i| i as f32).collect());
    let b = CpuBackend;
    let err = |tokens: &[u32], pos: &[i32], n_past| {
        embed_step(&b, &table, tokens, pos, n_past, 4).unwrap_err().to_string()
    };
    assert_eq!(err(&[], &[], 0), "forward: empty token list");
    assert_eq!(err(&[1, 2], &[0], 0), "forward: pos len 1 != tokens 2");
    assert_eq!(err(&[1, 2], &[0, 1], 3), "forward: KV overflow n=3 + t=2 > n_ctx=4");

    let x = embed_step(&b, &table, &[3, 0], &[2, 3], 2, 4).unwrap();
    assert_eq!(tutil::shape_of(&x), [2, 2]);
    assert_eq!(tutil::as_f32(&x).unwrap(), [6.0, 7.0, 0.0, 1.0]);
}

#[test]
fn norm_head_is_the_output_norm_then_the_lm_head_per_row() {
    let b = CpuBackend;
    let x = tutil::f32_tensor(vec![2, 2], vec![1.0, 2.0, -3.0, 0.5]);
    let norm = tutil::f32_tensor(vec![2], vec![1.0, 0.5]);
    let lm_head = tutil::f32_tensor(vec![VOCAB, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let rows = norm_head(&b, &x, &norm, 1e-6, &lm_head, VOCAB).unwrap();

    let normed = b.rms_norm(&x, &norm, 1e-6).unwrap();
    let want = tutil::as_f32(&b.matmul_q(&lm_head, &normed).unwrap()).unwrap().to_vec();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows.iter().flat_map(|l| l.values.clone()).collect::<Vec<_>>(), want);
}
