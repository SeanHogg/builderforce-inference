//! Prompts of a model whose experts are all in memory: how long its passes are, that nothing else
//! changes for them, and a stop in the middle of one.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

use super::paged_prompt::{answered, ask, long_prompt, spread};
use super::*;
use crate::test_support::TestHost;

/// The bytes that a pass of the model `bytes` holds for each of its tokens.
fn per_token(bytes: &[u8]) -> u64 {
    let header = ModelHeader::from_bytes(bytes).unwrap();
    let step = bfi_models::step_memory(&header, LoadOptions::default().cpu_kv_dtype()).unwrap();
    step.per_token + 4 * header.arch_u64("embedding_length").unwrap()
}

fn set_group(loaded: &mut Loaded, group: usize) {
    match &mut loaded.model {
        Runner::Cpu(_, passes) => *passes = group.into(),
        #[cfg(feature = "webgpu")]
        Runner::Gpu(_) => panic!("a load onto the CPU"),
    }
}

#[test]
fn regression_resident_experts_get_long_prompt_groups_and_nothing_else_changes() {
    // regression: a prompt went 4 tokens at a time, about one for each expert: 179 to 203 s for
    // 1,285 tokens of Qwen3 30B-A3B, against 80 s in long passes.
    let bytes = spread();
    let options = json!({ "prefixCacheBudgetBytes": 0 });
    let roomy = loaded(&bytes, u64::MAX, &options).unwrap();
    let (takes, info, each) = (roomy.takes, roomy.info(), per_token(&bytes));
    assert_eq!(roomy.model.prefill_group(), 512);
    // 4 tokens are counted by the load.
    for (free, group) in [(508 * each, 512), (508 * each - 1, 256), (4 * each, 8), (4 * each - 1, 4), (0, 4)] {
        let loaded = loaded(&bytes, takes + free, &options).unwrap();
        assert_eq!(loaded.model.prefill_group(), group, "{free} bytes free");
        assert_eq!((loaded.takes, loaded.info()), (takes, info.clone()), "{free} bytes free");
        assert_eq!(loaded.model.fresh_prompt_boundary(), None, "a rule of small models without experts");
    }
    assert_eq!(refusal(loaded(&bytes, takes - 1, &options)).kind, Kind::CpuMemoryExceeded);

    // The prefix cache goes before a longer group.
    let cached = loaded(&bytes, takes + 508 * each, &json!({})).unwrap();
    let cache = usize::try_from(508 * each).unwrap();
    assert!(cached.prefix.fits(cache) && !cached.prefix.fits(cache + 1));
    assert_eq!((cached.model.prefill_group(), cached.info()), (4, info));
}

#[test]
fn regression_long_groups_of_resident_experts_give_the_bits_of_short_ones() {
    let bytes = spread();
    let answer = |group: Option<usize>| {
        let mut resident = loaded(&bytes, u64::MAX, &json!({})).unwrap();
        if let Some(group) = group {
            set_group(&mut resident, group);
        }
        let (answer, logits) = answered(&mut resident, &long_prompt());
        (answer, logits.into_iter().map(f32::to_bits).collect::<Vec<_>>())
    };
    let want = answer(Some(4));
    for group in [None, Some(8), Some(64)] {
        assert_eq!(answer(group), want, "{group:?}");
    }
}

#[test]
fn regression_a_stop_ends_a_long_pass_of_resident_experts_and_the_next_chat_works() {
    // regression: only experts that are read from disk asked for a stop inside a pass.
    let bytes = spread();
    let fresh = |content: &str| answered(&mut loaded(&bytes, u64::MAX, &json!({})).unwrap(), content);
    let mut resident = loaded(&bytes, u64::MAX, &json!({})).unwrap();
    // The check is asked before the four experts are asked for, then before each runs: so this
    // ends the pass after its second expert.
    let stop_in_the_middle = |loaded: &Loaded| {
        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        loaded.stop_passes_when(Some(Arc::new(move || count.fetch_add(1, SeqCst) == 3)));
        calls
    };
    // In a new sequence, then in one that goes on from the turn before.
    for content in [long_prompt(), long_prompt() + "hgfedcba"] {
        let calls = stop_in_the_middle(&resident);
        let e = ask(&mut resident, &content).unwrap_err();
        assert_eq!((e.kind, e.to_string().as_str()), (Kind::Aborted, "aborted"));
        assert_eq!(calls.load(SeqCst), 4, "it ends there");
        assert!(resident.model.n_past() < content.len(), "nothing of the pass is kept");

        resident.stop_passes_when(None);
        assert_eq!(answered(&mut resident, &content), fresh(&content));
    }

    // The pass alone: the tokens before it stay, and it can be made again.
    let ids = resident.tokenizer.encode("abcdefgh", true).unwrap();
    let held = resident.model.n_past();
    assert!(held > 0);
    let calls = stop_in_the_middle(&resident);
    let e = block_on(resident.model.prefill(&ids, &TestHost)).unwrap_err();
    assert_eq!((e.kind, calls.load(SeqCst), resident.model.n_past()), (Kind::Aborted, 4, held));
    resident.stop_passes_when(None);
    block_on(resident.model.prefill(&ids, &TestHost)).unwrap();
    assert_eq!(resident.model.n_past(), held + ids.len());
}

#[test]
fn regression_a_request_on_resident_experts_is_stopped_by_its_own_flags_only() {
    let mut resident = loaded(&spread(), u64::MAX, &json!({})).unwrap();
    let mut stopped = |flag: bool| {
        let stop = resident.stop_on([Arc::new(AtomicBool::new(flag))]);
        assert_eq!(stop(), flag);
        ask(&mut resident, "abcd").is_err_and(|e| e.kind == Kind::Aborted)
    };
    assert!(!stopped(false));
    assert!(stopped(true));
    assert!(!stopped(false), "the flag of the request before does not matter");
    assert!(stopped(true));
    resident.stop_passes_when(None);
    ask(&mut resident, "abcd").expect("a check that is cleared stops nothing");
}

#[test]
fn regression_a_draft_goes_before_long_groups_of_resident_experts_and_keeps_short_ones() {
    let bytes = moe_gguf();
    // With a stated K/V budget a draft takes the same however much is left to it.
    let options = json!({ "kvBudgetBytes": 64 << 10, "prefixCacheBudgetBytes": 0 });
    let draft = loaded(&bytes, u64::MAX, &options).unwrap().takes;
    let mut with_draft = options.clone();
    with_draft["draftModel"] = json!({ "totalBytes": bytes.len() });
    let groups = |cap| {
        let loaded = load_from(&mut Streams::of(&[&bytes, &bytes]), cap, &with_draft).unwrap();
        let of_draft = loaded.draft.as_ref().expect("there is room for it").model.prefill_group();
        ((loaded.model.prefill_group(), of_draft), loaded.takes)
    };
    let (roomy, takes) = groups(u64::MAX);
    assert_eq!(roomy, (512, 4));
    // The load counts 17 tokens then: a draft and the token before it.
    let each = per_token(&bytes);
    for (free, group) in [(0, 16), (15 * each - 1, 16), (15 * each, 32)] {
        assert_eq!(groups(takes + draft + free).0, (group, 4), "{free} bytes free");
    }
}
