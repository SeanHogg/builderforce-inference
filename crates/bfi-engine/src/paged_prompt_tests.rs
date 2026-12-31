//! Prompts of a model whose experts are read from its file: long passes, the memory they take
//! from the experts, and a stop in the middle of one.

use std::sync::atomic::{AtomicBool, AtomicUsize,Ordering::SeqCst};
use std::sync::{Arc, Mutex};

use bfi_gguf::writer::write_gguf;
use bfi_gguf::{le_bytes_of, MetaValue};
use bfi_models::ExpertStats;

use super::family::glm;
use super::*;
use crate::chat::chat;
use crate::experts::process::with_left;
use crate::test_support::TestHost;

/// The `glm4moe` toy with a chat template that is the message alone, where token `t` goes to
/// experts `t % 4` and the one before it: any four letters in a row need all four.
pub(super) fn spread() -> Vec<u8> {
    let (whole, mut tensors) = taken_apart(&glm());
    let mut metadata = whole.header().metadata.clone();
    metadata.insert("tokenizer.chat_template".into(), MetaValue::String("{{ messages[0].content }}".into()));
    let mut change = |name: &str, value: &dyn Fn(usize, usize, f32) -> f32| {
        let tensor = tensors.iter_mut().find(|t| t.name == name).unwrap();
        let old = tensor.data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let new: Vec<f32> = old.enumerate().map(|(i, old)| value(i / 32, i % 32, old)).collect();
        tensor.data = le_bytes_of(&new);
    };
    // Large enough that the attention's output does not change the choice.
    change("token_embd.weight", &|token, i, old| if i == token % 4 { 1000.0 } else { old });
    change("blk.0.ffn_gate_inp.weight", &|expert, i, _| match i {
        i if i == expert => 1.0,
        i if i == (expert + 1) % 4 => 0.5,
        _ => 0.0,
    });
    write_gguf(&metadata, &tensors).unwrap()
}

/// 80 tokens.
pub(super) fn long_prompt() -> String {
    "abcdefgh".repeat(10)
}

pub(super) fn ask(loaded: &mut Loaded, content: &str) -> Result<Value, EngineError> {
    let request = json!({ "messages": [{ "role": "user", "content": content }], "max_tokens": 4, "temperature": 0 });
    let answer = block_on(chat(loaded, &request.to_string(), &TestHost, &mut |_| Ok(()), &|| false))?;
    Ok(serde_json::from_str::<Value>(&answer).unwrap()["choices"].clone())
}

/// The answer to `content`, and the logits of a token after it.
pub(super) fn answered(loaded: &mut Loaded, content: &str) -> (Value, Vec<f32>) {
    let answer = ask(loaded, content).unwrap();
    (answer, forward(loaded, &[0]))
}

fn stats(loaded: &Loaded) -> Arc<ExpertStats> {
    match &loaded.experts {
        Some(Experts::Paged { stats, .. }) => Arc::clone(stats),
        _ => panic!("its experts are read from disk"),
    }
}

/// The toy, its file, its sizes, and what it takes with all of it in memory.
fn toy_on_disk() -> (Vec<u8>, OnDisk, ExpertSizes, u64) {
    let bytes = spread();
    let sizes = ExpertSizes::of(&ModelHeader::from_bytes(&bytes).unwrap()).unwrap().unwrap();
    let takes = loaded(&bytes, u64::MAX, &json!({})).unwrap().takes;
    let file = OnDisk::new(&bytes);
    (bytes, file, sizes, takes)
}

#[test]
fn regression_a_long_prompt_reads_each_paged_expert_once() {
    // regression: a prompt read the experts again for every 4 of its tokens: 1.1 s a token on GLM 4.5 Air.
    let (bytes, file, sizes, _) = toy_on_disk();
    let options = file.and(json!({ "expertMemory": sizes.min_budget }));
    let mut resident = loaded(&bytes, u64::MAX, &json!({})).unwrap();
    assert_eq!(resident.model.prefill_group(), 512, "experts in memory have shorter groups");
    let want = answered(&mut resident, &long_prompt());

    let read = |short: bool| {
        let mut paged = loaded(&bytes, u64::MAX, &options).unwrap();
        assert_eq!(paged.model.prefill_group(), 2048);
        match &mut paged.model {
            Runner::Cpu(_, passes) if short => *passes = 4usize.into(),
            _ => (),
        }
        assert_eq!(answered(&mut paged, &long_prompt()), want, "short groups: {short}");
        stats(&paged).now().bytes_read
    };
    let (long, short) = (read(false), read(true));
    assert!(3 * long < short, "{long} bytes in one pass, {short} in groups of 4");
}

#[test]
fn regression_long_prompt_groups_refuse_and_page_no_model() {
    let (bytes, file, sizes, takes) = toy_on_disk();
    let least = sizes.least(takes);
    let with = |cap, options: Value| on(INEXACT, || loaded(&bytes, cap, &file.and(options)));
    let whole = with(takes, json!({})).unwrap();
    assert!(whole.paged().is_none());
    assert_eq!(whole.model.prefill_group(), 4);
    assert_eq!(refusal(with(least - 1, json!({}))).kind, Kind::CpuMemoryExceeded);

    let want = answered(&mut loaded(&bytes, u64::MAX, &json!({})).unwrap(), &long_prompt());
    let options = json!({ "expertMemory": sizes.min_budget, "prefixCacheBudgetBytes": 0 });
    for (free, shortest, longest) in [(0, 4, 4), (64 << 10, 8, 1024)] {
        let mut paged = with(least + free, options.clone()).unwrap();
        let group = paged.model.prefill_group();
        assert!((shortest..=longest).contains(&group), "{group} tokens with {free} bytes free");
        assert_eq!(answered(&mut paged, &long_prompt()), want, "{free} bytes free");
    }
}

#[test]
fn regression_a_long_pass_has_its_memory_from_the_experts_while_it_runs() {
    let (bytes, file, sizes, takes) = toy_on_disk();
    let size = sizes.min_budget + (4 << 20);
    let options = file.and(json!({ "expertMemory": size, "prefixCacheBudgetBytes": 0 }));
    let holds = sizes.others(takes) + size;
    // Nothing is free beside the experts' budget: by the host's limit, or on the machine, where
    // half of what is left is the reserve.
    // regression: with a stated size, what the limit left was taken without a look at the machine.
    assert!(holds < 2 * GIB);
    for (cap, machine) in [(holds, u64::MAX), (u64::MAX, 2 * holds)] {
        let mut paged = on(with_left(machine), || loaded(&bytes, cap, &options)).unwrap();
        assert!(paged.model.prefill_group() >= 128, "{}", paged.model.prefill_group());
        assert_eq!(budget(&paged), size);
        let (stats, seen) = (stats(&paged), Arc::new(Mutex::new(Vec::new())));
        let look = (Arc::clone(&stats), Arc::clone(&seen));
        paged.stop_passes_when(Some(Arc::new(move || {
            look.1.lock().unwrap().push(look.0.now().budget_bytes);
            false
        })));
        ask(&mut paged, &long_prompt()).unwrap();
        paged.stop_passes_when(None);
        let seen = seen.lock().unwrap();
        assert!(seen[0] < size, "the prompt's pass takes some of it");
        assert_eq!(seen.last(), Some(&size), "a token's pass takes none");
        assert_eq!(stats.now().budget_bytes, size);
    }
}

#[test]
fn a_command_is_stopped_by_its_own_flags_only() {
    let (bytes, file, sizes, _) = toy_on_disk();
    let options = file.and(json!({ "expertMemory": sizes.min_budget }));
    let mut paged = loaded(&bytes, u64::MAX, &options).unwrap();
    let flag = || Arc::new(AtomicBool::new(false));
    // Whether the check says so, and whether a pass asks the same one.
    let mut stops = |cancel: &Arc<AtomicBool>, unload: &Arc<AtomicBool>, before: bool| {
        let stop = paged.stop_on([Arc::clone(cancel), Arc::clone(unload)]);
        assert_eq!(stop(), before);
        ask(&mut paged, "abcd").is_err_and(|e| e.kind == Kind::Aborted)
    };
    let (first, unload) = (flag(), flag());
    assert!(!stops(&first, &unload, false));
    first.store(true, SeqCst);
    assert!(stops(&first, &unload, true), "its own flag");
    assert!(!stops(&flag(), &unload, false), "the flag of an earlier command does not matter");
    unload.store(true, SeqCst);
    assert!(stops(&flag(), &unload, true), "every command ends for an unload");
}

#[test]
fn regression_a_stop_ends_a_long_pass_and_the_next_chat_works() {
    // regression: a stop was seen between two passes only, and a long one can take minutes.
    let (bytes, file, sizes, _) = toy_on_disk();
    let options = file.and(json!({ "expertMemory": sizes.min_budget }));
    let fresh = |content: &str| answered(&mut loaded(&bytes, u64::MAX, &json!({})).unwrap(), content);
    let mut paged = loaded(&bytes, u64::MAX, &options).unwrap();
    // In a new sequence, then in one that goes on from the turn before.
    for content in [long_prompt(), long_prompt() + "hgfedcba"] {
        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        // Two of the four experts have room at once. The check is asked before those two are asked
        // for, then before each runs: so this ends the pass after its first expert.
        paged.stop_passes_when(Some(Arc::new(move || count.fetch_add(1, SeqCst) == 2)));
        let e = ask(&mut paged, &content).unwrap_err();
        assert_eq!((e.kind, e.to_string().as_str()), (Kind::Aborted, "aborted"));
        assert_eq!(calls.load(SeqCst), 3, "it ends there");
        assert!(paged.model.n_past() < content.len(), "nothing of the pass is kept");
        assert_eq!(budget(&paged), sizes.min_budget);

        paged.stop_passes_when(None);
        assert_eq!(answered(&mut paged, &content), fresh(&content));
    }
}

#[test]
fn regression_auto_gives_a_paged_model_long_prompt_groups() {
    let (bytes, file, sizes, takes) = toy_on_disk();
    let options = file.and(json!({ "prefixCacheBudgetBytes": 0 }));
    // The host's limit leaves room for the pass; the experts are over it.
    let cap = takes - 1;
    let paged = on(with_left(u64::MAX), || loaded(&bytes, cap, &options)).unwrap();
    assert_eq!(budget(&paged), sizes.max_budget());
    assert!(paged.model.prefill_group() > 4);
}
