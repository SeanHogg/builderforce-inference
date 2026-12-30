//! The prefix-reuse path on a toy `Model` (no GGUF, no tokenizer): the cache must resume
//! what it has seen, never change the logits, and keep several conversations.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use bfi_models::{Logits, Model, SeqState, Session, StateLayout};

use super::*;
use crate::test_support::block_on;

const V: usize = 64;
const CTX: usize = 128;

/// Next-token logits are a function of the WHOLE history (and, for the recurrent toy, a
/// running sum), so a wrongly restored state shows up as different logits.
struct Toy {
    ctx: usize,
    recurrent: bool,
    forwarded: Arc<AtomicUsize>,
    /// `n_vocab` (the speculative tests give a draft a different one).
    vocab: usize,
    /// A "draft" that disagrees with the target: when `Some(n)`, its argmax is shifted by
    /// one whenever `hash % n == 0` (`Some(1)` = always wrong).
    skew: Option<usize>,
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
        self.vocab
    }
    fn n_ctx(&self) -> usize {
        self.ctx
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
    fn forward(&self, tokens: &[u32], _pos: &[i32], state: &mut SeqState) -> anyhow::Result<Logits> {
        anyhow::ensure!(state.n + tokens.len() <= self.ctx, "toy KV overflow");
        state.make_room(tokens.len(), self.ctx)?;
        self.forwarded.fetch_add(tokens.len(), Ordering::SeqCst);
        for &t in tokens {
            let n = state.n;
            state.host_mut()?.k[0].as_f32_mut()?[n] = t as f32;
            if let Some(r) = state.host_mut()?.recurrent[0].as_mut() {
                r.as_f32_mut()?[0] += t as f32;
            }
            state.n += 1;
        }
        let history = &state.host()?.k[0].as_f32()?[..state.n];
        let acc = state.host()?.recurrent[0].as_ref().map_or(0.0, |r| r.as_f32().unwrap()[0]);
        let hash = history.iter().fold(acc as usize, |h, &x| (h * 31 + x as usize + 1) % 9973);
        let wrong = self.skew.is_some_and(|n| hash % n == 0);
        let mut values = vec![0.0; self.vocab];
        values[(hash + usize::from(wrong)) % self.vocab] = 10.0;
        Ok(Logits { values })
    }
    fn state_layout(&self) -> StateLayout {
        StateLayout {
            n_layer: 1,
            n_ctx: self.ctx,
            n_head_kv: 1,
            head_dim: 1,
            kv_values: Default::default(),
            n_recurrent: usize::from(self.recurrent),
            recurrent_shape: if self.recurrent { [1, 1, 1] } else { [0, 0, 0] },
            kv_dtype: bfi_core::DType::F32,
        }
    }
}

struct TestHost;
impl Host for TestHost {
    fn now_secs(&self) -> u64 {
        0
    }
    async fn yield_now(&self) {}
}

fn runner(recurrent: bool) -> (Runner, Arc<AtomicUsize>) {
    toy_runner(recurrent, V, None)
}

fn toy_runner(recurrent: bool, vocab: usize, skew: Option<usize>) -> (Runner, Arc<AtomicUsize>) {
    let forwarded = Arc::new(AtomicUsize::new(0));
    let model = Toy { ctx: CTX, recurrent, forwarded: forwarded.clone(), vocab, skew };
    (Runner::Cpu(Session::try_new(Box::new(model), 0).unwrap(), crate::runner::CPU_PREFILL_YIELD_TOKENS), forwarded)
}

/// A prompt of `n` tokens from `salt` (distinct salts share no prefix).
fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 3 + salt) % V as u32).collect()
}

/// One request as `chat` runs it: resume, feed `reply`, cache the finished sequence.
/// Returns (tokens reused, tokens the model forwarded to resume, logits at the prompt's end).
fn request(
    model: &mut Runner,
    cache: &mut PrefixCache,
    fwd: &AtomicUsize,
    ids: &[u32],
    reply: &[u32],
) -> (usize, usize, Vec<f32>) {
    let before = fwd.load(Ordering::SeqCst);
    let stop = || false;
    let Prefilled { reused, logits: end_logits } = block_on(begin(model, cache, None, ids, &TestHost, &stop)).unwrap();
    let forwarded = fwd.load(Ordering::SeqCst) - before;
    let mut held = ids.to_vec();
    let mut logits = end_logits.clone();
    for &t in reply {
        logits = block_on(model.logits(&[t], &TestHost)).unwrap();
        held.push(t);
    }
    assert_eq!(held.len(), model.n_past());
    block_on(model.snapshot(cache, &held, &logits)).unwrap();
    (reused, forwarded, end_logits)
}

#[test]
fn regression_live_rows_match_cold_logits_across_edits_and_recurrent_boundaries() {
    for recurrent in [false, true] {
        let original = prompt(76, 1);
        for (len, expected) in [(76, 76), (80, 76), (70, if recurrent { 0 } else { 69 })] {
            let (mut model, fwd) = runner(recurrent);
            let mut cache = PrefixCache::new(1 << 20);
            request(&mut model, &mut cache, &fwd, &original, &[]);
            let live = cache.last_snapshot_id();
            assert!(live.is_some());
            let ids = prompt(len, 1);
            // A restore allocates new rows while the previous ones are still
            // held. An exact live hit must keep the same allocation.
            let address = |runner: &Runner| match runner {
                Runner::Cpu(s, ..) => s.state().host().unwrap().k[0].as_f32().unwrap().as_ptr(),
                #[cfg(feature = "webgpu")]
                Runner::Gpu(_) => unreachable!(),
            };
            let before = address(&model);
            let got = block_on(begin(&mut model, &mut cache, live, &ids, &TestHost, &|| false)).unwrap();
            if len == original.len() {
                assert_eq!(before, address(&model), "an exact hit rebuilt the KV cache");
            }
            assert_eq!(got.reused, expected);
            assert_eq!(got.logits, fresh_logits(recurrent, &ids));
            assert_eq!(model.n_past(), len);
        }
    }
}

#[test]
fn regression_recurrent_chat_can_change_its_assistant_preamble() {
    let (mut m, forwarded) = runner(true);
    let first = prompt(112, 1);
    let mut follow = first[..103].to_vec();
    follow.extend([44, 17, 26, 3]);
    for (budget, expected) in [(1 << 20, 80), (1500, 0), (128, 0), (0, 0)] {
        let mut cache = PrefixCache::new(budget);
        let (_, _, initial) = request(&mut m, &mut cache, &forwarded, &first, &[]);
        assert_eq!(initial, fresh_logits(true, &first));
        let (reused, fed, logits) = request(&mut m, &mut cache, &forwarded, &follow, &[]);
        assert_eq!((reused, fed), (expected, follow.len() - expected));
        assert_eq!(logits, fresh_logits(true, &follow));
        assert!(cache.used_bytes() <= budget);
    }
}

fn fresh_logits(recurrent: bool, ids: &[u32]) -> Vec<f32> {
    let (mut m, f) = runner(recurrent);
    let mut cache = PrefixCache::new(0);
    request(&mut m, &mut cache, &f, ids, &[]).2
}

#[test]
fn regression_alternating_conversations_both_keep_their_prefix() {
    let (mut m, f) = runner(false);
    let mut cache = PrefixCache::new(1 << 20);
    let (a, b) = (prompt(20, 1), prompt(20, 2));
    let reply = [7, 8];
    assert_eq!(request(&mut m, &mut cache, &f, &a, &reply).0, 0);
    assert_eq!(request(&mut m, &mut cache, &f, &b, &reply).0, 0);

    // Each next turn extends its own conversation (prompt + reply + a new message).
    let mut a2 = a.clone();
    a2.extend(reply);
    a2.extend([40, 41, 42]);
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &a2, &reply);
    assert_eq!((reused, forwarded), (22, 3), "A resumed although B ran in between");
    assert_eq!(logits, fresh_logits(false, &a2), "a restored state gives the logits a cold run gives");

    let mut b2 = b.clone();
    b2.extend(reply);
    b2.extend([50, 51]);
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &b2, &reply);
    assert_eq!((reused, forwarded), (22, 2));
    assert_eq!(logits, fresh_logits(false, &b2));
}

#[test]
fn regression_kv_only_model_rewinds_to_the_shared_prefix() {
    let (mut m, f) = runner(false);
    let mut cache = PrefixCache::new(1 << 20);
    let a = prompt(30, 1);
    request(&mut m, &mut cache, &f, &a, &[9, 9, 9]);
    // Shares 20 tokens, then diverges: rewind to 20 and feed the 4 new ones.
    let mut edited = a[..20].to_vec();
    edited.extend([60, 61, 62, 63]);
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &edited, &[]);
    assert_eq!((reused, forwarded), (20, 4));
    assert_eq!(logits, fresh_logits(false, &edited));
    // The identical prompt again resumes at its end with no forward at all.
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &edited, &[]);
    assert_eq!((reused, forwarded), (edited.len(), 0));
    assert_eq!(logits, fresh_logits(false, &edited));
}

#[test]
fn regression_recurrent_model_resumes_only_at_an_exact_entry_end() {
    let (mut m, f) = runner(true);
    let mut cache = PrefixCache::new(1 << 20);
    let a = prompt(20, 1);
    request(&mut m, &mut cache, &f, &a, &[]);
    // A shared prefix that ends inside the entry cannot be rewound: full recompute.
    let mut diverged = a[..12].to_vec();
    diverged.extend([60, 61]);
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &diverged, &[]);
    assert_eq!((reused, forwarded), (0, diverged.len()));
    assert_eq!(logits, fresh_logits(true, &diverged));
    // Extending the entry resumes at its exact end.
    let mut longer = a.clone();
    longer.extend([5, 6, 7]);
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &longer, &[]);
    assert_eq!((reused, forwarded), (20, 3));
    assert_eq!(logits, fresh_logits(true, &longer));
}

#[test]
fn regression_prefix_budget_evicts_the_least_recently_used_conversation() {
    let (mut m, f) = runner(false);
    // One 20-token entry is ~370 B (tokens + logits + K/V rows): two do not fit.
    let mut cache = PrefixCache::new(500);
    let (a, b) = (prompt(20, 1), prompt(20, 2));
    request(&mut m, &mut cache, &f, &a, &[]);
    request(&mut m, &mut cache, &f, &b, &[]);
    assert_eq!(cache.len(), 1, "A was evicted to make room for B");
    assert!(cache.used_bytes() <= 500);
    let (reused, ..) = request(&mut m, &mut cache, &f, &a, &[]);
    assert_eq!(reused, 0, "an evicted conversation recomputes");
}

#[test]
fn regression_a_zero_budget_disables_reuse() {
    let (mut m, f) = runner(false);
    let mut cache = PrefixCache::new(0);
    let a = prompt(20, 1);
    request(&mut m, &mut cache, &f, &a, &[]);
    let (reused, forwarded, _) = request(&mut m, &mut cache, &f, &a, &[]);
    assert_eq!((reused, forwarded, cache.len()), (0, 20, 0));
}

const PAGE: usize = 4;

fn paged_cache() -> PrefixCache {
    PrefixCache::with_page_tokens(1 << 20, PAGE)
}

#[test]
fn regression_paged_alternating_conversations_resume_at_a_page_boundary() {
    let (mut m, f) = runner(false);
    let mut cache = paged_cache();
    let (a, b) = (prompt(21, 1), prompt(21, 2));
    let reply = [7, 8];
    assert_eq!(request(&mut m, &mut cache, &f, &a, &reply).0, 0);
    assert_eq!(request(&mut m, &mut cache, &f, &b, &reply).0, 0);

    // A's next turn: 26 tokens, of which 5 whole pages (20 tokens) were cached.
    let mut a2 = a.clone();
    a2.extend(reply);
    a2.extend([40, 41, 42]);
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &a2, &reply);
    assert_eq!((reused, forwarded), (20, 6), "page-aligned reuse, the rest is forwarded");
    assert_eq!(reused % PAGE, 0);
    assert_eq!(logits, fresh_logits(false, &a2), "restored pages give the logits a cold run gives");
}

#[test]
fn regression_paged_divergence_mid_page_reuses_only_whole_shared_pages() {
    let (mut m, f) = runner(false);
    let mut cache = paged_cache();
    let a = prompt(30, 1);
    request(&mut m, &mut cache, &f, &a, &[9, 9, 9]);
    // Shares 10 tokens (2 whole pages + 2), then diverges.
    let mut edited = a[..10].to_vec();
    edited.extend([60, 61, 62, 63]);
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &edited, &[]);
    assert_eq!((reused, forwarded), (8, 6));
    assert_eq!(logits, fresh_logits(false, &edited));
    // The identical prompt again: every whole page, one page's worth left to forward.
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &edited, &[]);
    assert_eq!((reused, forwarded), (12, 2));
    assert_eq!(logits, fresh_logits(false, &edited));
}

#[test]
fn regression_paged_prompt_ending_on_a_page_boundary_still_forwards_a_page() {
    let (mut m, f) = runner(false);
    let mut cache = paged_cache();
    let a = prompt(16, 1);
    request(&mut m, &mut cache, &f, &a, &[]);
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &a, &[]);
    assert_eq!((reused, forwarded), (12, 4), "pages carry no logits: the last page is recomputed");
    assert_eq!(logits, fresh_logits(false, &a));
}

#[test]
fn regression_paged_mode_keeps_recurrent_models_as_whole_snapshots() {
    let (mut m, f) = runner(true);
    let mut cache = paged_cache();
    let a = prompt(20, 1);
    request(&mut m, &mut cache, &f, &a, &[]);
    assert_eq!(cache.page_count(), 0, "a recurrent state cannot be paged");
    let mut diverged = a[..12].to_vec();
    diverged.extend([60, 61]);
    let (reused, forwarded, _) = request(&mut m, &mut cache, &f, &diverged, &[]);
    assert_eq!((reused, forwarded), (0, diverged.len()));
    let mut longer = a.clone();
    longer.extend([5, 6, 7]);
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &longer, &[]);
    assert_eq!((reused, forwarded), (20, 3), "resumes at the exact entry end, as before");
    assert_eq!(logits, fresh_logits(true, &longer));
}

#[test]
fn regression_page_tokens_zero_behaves_as_whole_snapshots() {
    let (mut m, f) = runner(false);
    let mut cache = PrefixCache::with_page_tokens(1 << 20, 0);
    let a = prompt(30, 1);
    request(&mut m, &mut cache, &f, &a, &[9, 9, 9]);
    let mut edited = a[..20].to_vec();
    edited.extend([60, 61, 62, 63]);
    let (reused, forwarded, logits) = request(&mut m, &mut cache, &f, &edited, &[]);
    assert_eq!((reused, forwarded), (20, 4), "the unpaged rewind to the exact shared length");
    assert_eq!(logits, fresh_logits(false, &edited));
    assert_eq!(cache.page_count(), 0);
}

#[test]
fn regression_result_json_carries_reused_prefix_tokens() {
    let out: serde_json::Value = serde_json::from_str(&with_reuse(r#"{"id":"c","usage":{}}"#, 17)).unwrap();
    assert_eq!(out["reusedPrefixTokens"], 17);
    assert_eq!(out["id"], "c");
    let miss: serde_json::Value = serde_json::from_str(&with_reuse("{}", 0)).unwrap();
    assert_eq!(miss["reusedPrefixTokens"], 0);
}

mod spec;
mod template;

#[test]
fn regression_cpu_prefill_polls_for_abort_between_larger_groups_and_keeps_the_tail() {
    let ids = prompt(67, 1);
    let (mut baseline, _) = runner(false);
    let expected = block_on(prefill(&mut baseline, &ids, &TestHost, &|| false)).unwrap();
    for group in [8, 16, 32] {
        let (mut model, forwarded) = runner(false);
        match &mut model {
            Runner::Cpu(_, limit) => *limit = group,
            #[cfg(feature = "webgpu")]
            Runner::Gpu(_) => unreachable!(),
        }
        let stop = || forwarded.load(Ordering::SeqCst) > 0;
        let err = block_on(prefill(&mut model, &ids, &TestHost, &stop)).unwrap_err();
        assert_eq!(err.kind, Kind::Aborted);
        assert_eq!(forwarded.load(Ordering::SeqCst), group);
        model.reset();
        let actual = block_on(prefill(&mut model, &ids, &TestHost, &|| false)).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(model.n_past(), ids.len());
    }
}

#[test]
fn regression_small_qwen_reserves_once_after_abort_and_context_checks() {
    let make = |params, group| {
        let model = Toy {
            ctx: 512, recurrent: false, forwarded: Arc::new(AtomicUsize::new(0)), vocab: V, skew: None,
        };
        Runner::Cpu(Session::try_new(Box::new(model), params).unwrap(), group)
    };
    let rows = |m: &Runner| match m {
        Runner::Cpu(s, _) => s.state().host().unwrap().k[0].shape[0],
        #[cfg(feature = "webgpu")]
        Runner::Gpu(_) => unreachable!(),
    };
    let ids = prompt(300, 2);
    let mut baseline = make(600_000_000, 4);
    let expected = block_on(prefill(&mut baseline, &ids, &TestHost, &|| false)).unwrap();
    assert_eq!(rows(&baseline), 512);
    let mut bigger = make(1_700_000_000, 16);
    block_on(prefill(&mut bigger, &ids, &TestHost, &|| false)).unwrap();
    assert_eq!(rows(&bigger), 512);
    for group in [16, 32] {
        let mut m = make(600_000_000, group);
        let err = block_on(prefill(&mut m, &ids, &TestHost, &|| true)).unwrap_err();
        assert_eq!(err.kind, Kind::Aborted);
        assert_eq!(rows(&m), 256);
        let err = block_on(prefill(&mut m, &prompt(513, 2), &TestHost, &|| false)).unwrap_err();
        assert_eq!(err.kind, Kind::ContextExceeded);
        assert_eq!((m.n_past(), rows(&m)), (0, 256));
        let logits = block_on(prefill(&mut m, &ids, &TestHost, &|| false)).unwrap();
        assert_eq!(logits, expected);
        assert_eq!(rows(&m), 316);
        for _ in 0..16 {
            block_on(m.logits(&[1], &TestHost)).unwrap();
        }
        assert_eq!((m.n_past(), rows(&m)), (316, 316));
        block_on(m.logits(&[1], &TestHost)).unwrap();
        assert_eq!((m.n_past(), rows(&m)), (317, 512));
        let mut full = make(600_000_000, group);
        block_on(prefill(&mut full, &prompt(509, 2), &TestHost, &|| false)).unwrap();
        assert_eq!(rows(&full), 512);
    }
}
