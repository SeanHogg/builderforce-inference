//! Decode-loop tests on a toy `Model` (no GGUF): speculative decoding must reproduce
//! plain greedy decode exactly, roll back rejected drafts on both state kinds, and the
//! prefix cache must resume prompts it has seen.

use std::sync::Arc;

use anyhow::Result;
use bfi_core::{Backend, CpuBackend, Tensor};
use bfi_models::{Logits, Model, SeqState, StateLayout};

use super::*;

pub(super) const V: usize = 6;
pub(super) const CTX: usize = 128;

/// Next token = a function of the WHOLE history the state holds, so a wrong rollback
/// shows up as divergent output. KV toy: history lives in K rows (rewound by `n`).
/// Recurrent toy: additionally folds every token into a running sum.
pub(super) struct Toy {
    pub(super) recurrent: bool,
    /// Every `noise`-th position the next token is shifted (0 = never): a DRAFT toy that
    /// disagrees with the target there.
    pub(super) noise: usize,
}

fn rule(history: &[u32], acc: f32) -> u32 {
    let n = history.len();
    let last = *history.last().unwrap_or(&0) as usize;
    // A 1→2→3→4→1 cycle that prompt lookup drafts well, broken every 5th position
    // (and, for the recurrent toy, by the running sum) so some drafts are rejected.
    let cycle = [1, 2, 3, 4, 1, 1];
    let mut next = if n.is_multiple_of(5) { (last + 2) % V } else { cycle[last] };
    if acc as usize % 7 == 3 {
        next = (next + 1) % V;
    }
    next as u32
}

impl Model for Toy {
    fn architecture(&self) -> &'static str {
        "toy"
    }
    fn n_layer(&self) -> usize {
        1
    }
    fn n_embd(&self) -> usize {
        1
    }
    fn n_vocab(&self) -> usize {
        V
    }
    fn n_ctx(&self) -> usize {
        CTX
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
    fn forward(&self, tokens: &[u32], _pos: &[i32], state: &mut SeqState) -> Result<Logits> {
        anyhow::ensure!(state.n + tokens.len() <= CTX, "toy KV overflow");
        let mut acc = 0.0;
        for &t in tokens {
            let n = state.n;
            match &mut state.host_mut()?.k[0].storage {
                bfi_core::Storage::F32(rows) => rows[n] = t as f32,
                _ => unreachable!(),
            }
            state.n += 1;
            if self.recurrent {
                if let Some(Tensor { storage: bfi_core::Storage::F32(r), .. }) = state.host_mut()?.recurrent[0].as_mut() {
                    r[0] += t as f32;
                    acc = r[0];
                }
            }
        }
        let history: Vec<u32> = state.host()?.k[0].as_f32()?[..state.n].iter().map(|&x| x as u32).collect();
        let mut next = rule(&history, acc) as usize;
        if self.noise > 0 && history.len().is_multiple_of(self.noise) {
            next = (next + 3) % V;
        }
        let mut values = vec![0.0; V];
        values[next] = 10.0;
        Ok(Logits { values })
    }
    /// A stand-in pool: (tokens fed, last token), so a test sees exactly what reached the model.
    fn embed_last(&self, tokens: &[u32], _pos: &[i32], state: &mut SeqState) -> Result<Vec<f32>> {
        anyhow::ensure!(state.n + tokens.len() <= state.host()?.k[0].shape[0], "toy embed: state smaller than the input");
        state.n += tokens.len();
        Ok(vec![tokens.len() as f32, *tokens.last().unwrap() as f32])
    }
    fn state_layout(&self) -> StateLayout {
        StateLayout {
            n_layer: 1,
            n_ctx: CTX,
            n_head_kv: 1,
            head_dim: 1,
            kv_values: Default::default(),
            n_recurrent: usize::from(self.recurrent),
            recurrent_shape: if self.recurrent { [1, 1, 1] } else { [0, 0, 0] },
            kv_dtype: bfi_core::DType::F32,
        }
    }
}

/// The toy's six-piece vocabulary.
pub(super) fn toy_tokenizer() -> Tokenizer {
    let tokens: Vec<String> = ["a", "b", "c", "d", "e", "f"].into_iter().map(String::from).collect();
    Tokenizer::from_parts(tokens, Vec::new())
}

pub(super) fn engine(recurrent: bool, spec: Option<SpecLookup>) -> Engine {
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    Engine {
        model: Box::new(Toy { recurrent, noise: 0 }),
        tokenizer: toy_tokenizer(),
        pieces: OnceLock::new(),
        placement: Placement::host(backend.name()),
        prefix_cache: PrefixCache::new(DEFAULT_PREFIX_CACHE_BYTES),
        last_batch_decode_steps: 0,
        options: EngineOptions { spec_lookup: spec, ..EngineOptions::default() },
        spec_stats: SpecStats::default(),
        last_generated: 0,
        last_unforwarded: 0,
        last_prompt: 0,
        last_finish: Finish::Stop,
        draft: None,
        weight_bytes: 0,
    }
}

pub(super) fn run(e: &mut Engine, prompt: &[u32], params: &SampleParams) -> Vec<u32> {
    let mut slot = e.prefill_ids(prompt.to_vec(), params, false).unwrap();
    while !slot.done {
        e.step(&mut slot, params).unwrap();
    }
    e.finish(slot)
}

pub(super) fn greedy(max_tokens: u32) -> SampleParams {
    SampleParams { max_tokens, temperature: 0.0, ..SampleParams::default() }
}

pub(super) const PROMPT: [u32; 9] = [1, 2, 3, 4, 1, 2, 3, 4, 1];

#[test]
fn regression_a_token_appended_without_its_forward_is_counted_unforwarded() {
    let mut e = engine(false, None);
    let params = greedy(6);
    let mut slot = e.prefill_ids(PROMPT.to_vec(), &params, false).unwrap();
    assert_eq!(slot.state.n, PROMPT.len(), "the prompt is forwarded whole");
    assert_eq!(Engine::unforwarded(&slot), 0);
    while !slot.done {
        e.step(&mut slot, &params).unwrap();
    }
    assert_eq!(Engine::unforwarded(&slot), 0, "a max-tokens run forwards every token it made");
    // A completed tool call ends the sequence after appending its last token, unforwarded.
    slot.all_ids.push(1);
    assert_eq!(Engine::unforwarded(&slot), 1);
}

#[test]
fn embed_ids_runs_the_model_pass_on_a_state_sized_to_the_input() {
    let e = engine(false, None);
    // The toy's embed_last refuses a state smaller than the input, so this passes only
    // because the engine sizes the sequence to the ids, not to the toy's 128-token context.
    assert_eq!(e.embed_ids(&[1, 2, 3]).unwrap(), vec![3.0, 3.0]);
    assert_eq!(e.embed_ids(&[4]).unwrap(), vec![1.0, 4.0]);
}

#[test]
fn embed_ids_refuses_an_empty_input() {
    assert!(engine(false, None).embed_ids(&[]).is_err());
}

#[test]
fn spec_lookup_greedy_matches_plain_decode_kv_state() {
    let params = greedy(40);
    let plain = run(&mut engine(false, None), &PROMPT, &params);
    let mut spec = engine(false, Some(SpecLookup::default()));
    let fast = run(&mut spec, &PROMPT, &params);
    assert_eq!(plain.len(), 40);
    assert_eq!(fast, plain, "speculative greedy must be token-identical");
    let st = spec.spec_stats();
    assert!(st.verify_passes > 0 && st.accepted > 0, "{st:?}");
    assert!(st.accepted < st.drafted, "the toy breaks the cycle, so some drafts are rejected: {st:?}");
    // Fewer model passes than tokens: that is the speedup.
    assert!(st.verify_passes < 40);
}

#[test]
fn spec_lookup_rolls_back_recurrent_state() {
    let params = greedy(40);
    let plain = run(&mut engine(true, None), &PROMPT, &params);
    let mut spec = engine(true, Some(SpecLookup::default()));
    let fast = run(&mut spec, &PROMPT, &params);
    assert_eq!(fast, plain, "recurrent rollback must restore the snapshot exactly");
    assert!(spec.spec_stats().accepted > 0);
}

#[test]
fn spec_lookup_respects_max_tokens_and_context() {
    for max in [1u32, 2, 3, 7] {
        let mut e = engine(false, Some(SpecLookup { draft_len: 8, ..SpecLookup::default() }));
        assert_eq!(run(&mut e, &PROMPT, &greedy(max)).len(), max as usize);
    }
    // Generating to the context limit never overflows the KV.
    let mut e = engine(false, Some(SpecLookup::default()));
    let out = run(&mut e, &PROMPT, &greedy((CTX - PROMPT.len()) as u32 - 1));
    assert_eq!(out.len(), CTX - PROMPT.len() - 1);
}

#[test]
fn spec_lookup_sampling_runs_to_length() {
    let params = SampleParams { max_tokens: 30, temperature: 0.8, seed: 7, ..SampleParams::default() };
    let mut e = engine(false, Some(SpecLookup::default()));
    let out = run(&mut e, &PROMPT, &params);
    assert_eq!(out.len(), 30);
    assert!(out.iter().all(|&t| (t as usize) < V));
}

#[test]
fn regression_a_recurrent_prompt_is_still_cached_at_prefill() {
    // A KV prompt is served by the completion entry (rewound), so it is not copied at
    // prefill; a recurrent state cannot rewind, so its prompt entry is still kept.
    let params = greedy(5);
    let mut e = engine(true, None);
    let first = run(&mut e, &PROMPT, &params);
    let before = e.forwarded_tokens();
    assert_eq!(run(&mut e, &PROMPT, &params), first);
    assert_eq!(e.forwarded_tokens() - before, 0, "the retry resumed from the prompt entry");
}

#[test]
fn regression_unconstrained_logits_are_sampled_without_a_copy() {
    let mut e = engine(false, None);
    let params = greedy(5);
    let mut slot = e.prefill_ids(PROMPT.to_vec(), &params, false).unwrap();
    let logits = &slot.logits.values;
    let view = e.masked(logits, &slot, &params).unwrap();
    assert!(matches!(view, std::borrow::Cow::Borrowed(_)), "no constraint, no copy");
    assert_eq!(view.as_ptr(), logits.as_ptr(), "the model's own logits");

    // A constraint masks a copy; the slot's logits are left as the model produced them.
    let only_two = SampleParams { grammar: Some("root ::= id(2)".into()), ..greedy(5) };
    let before = logits.clone();
    let masked = e.masked(logits, &slot, &only_two).unwrap();
    assert!(matches!(masked, std::borrow::Cow::Owned(_)));
    assert_eq!(e.pick(&mut slot, &only_two).unwrap(), 2);
    assert_eq!(&slot.logits.values, &before);
    assert_eq!(e.pick(&mut slot, &params).unwrap(), crate::sample(&before, &slot.all_ids, &params), "greedy over the originals");
}

#[test]
fn regression_kv_prompt_is_not_copied_at_prefill() {
    let params = greedy(5);
    let mut e = engine(false, None);
    let slot = e.prefill_ids(PROMPT.to_vec(), &params, false).unwrap();
    assert!(e.prefix_cache.is_empty(), "a single KV sequence is cached at finish, not copied at prefill");
    assert_eq!(e.prefix_cache_bytes(), 0);
    drop(slot);

    // A batch shares the prompt state with its other sequences right away.
    let mut b = engine(false, None);
    let _slot = b.prefill_ids(PROMPT.to_vec(), &params, true).unwrap();
    let hit = b.prefix_cache.lookup(&PROMPT).expect("batch prompt cached at prefill");
    assert_eq!(hit.matched, PROMPT.len());
    assert!(b.prefix_cache_bytes() > 0);
}

#[test]
fn completion_is_cached_and_resumes_the_next_prompt() {
    // `forwarded_tokens` counts PREFILL forwards (cache misses), not decode steps.
    let params = greedy(10);
    let mut e = engine(false, None);
    let first = run(&mut e, &PROMPT, &params);
    assert_eq!(e.forwarded_tokens() as usize, PROMPT.len());

    // Next turn = prompt + answer + new text: only the new text is forwarded, because
    // the finished sequence (prompt + generated) was cached on completion.
    let mut turn2 = PROMPT.to_vec();
    turn2.extend(&first);
    turn2.extend([5, 0]);
    let before = e.forwarded_tokens();
    let _ = run(&mut e, &turn2, &params);
    assert_eq!(e.forwarded_tokens() - before, 2);

    // The first prompt again: rewinds the longer entry, forwarding one token for logits.
    let before = e.forwarded_tokens();
    let again = run(&mut e, &PROMPT, &params);
    assert_eq!(again, first);
    assert_eq!(e.forwarded_tokens() - before, 1);
}

#[test]
fn an_engine_names_the_backend_it_holds() {
    assert_eq!(engine(false, None).device(), "cpu");
}
