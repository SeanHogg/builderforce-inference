//! `BFI_BACKEND` = this system's GPU: `bfi-runtime`'s `Engine` runs qwen3 on it and says what
//! this crate's GPU engine says. One test at a time ([`gpu_alone`]): the variable, the device
//! and the memory it runs out of are the process's.

mod common;
mod runtime;
mod toy;

use std::ops::ControlFlow;
use std::sync::{Mutex, MutexGuard, PoisonError};

use bfi_core::resident::Gpu;
use bfi_engine::{AdapterInfo, BackendChoice, HostProfile};
use bfi_gguf::{TYPE_F32, TYPE_Q4_0};
use bfi_runtime::{DeviceUsage, Engine, EngineOptions, SpecDraft, SpecLookup};
use common::{ask, chat, load, saying};
use runtime::planned;
use serde_json::json;

const GPU: &str = if cfg!(target_os = "macos") { "metal" } else { "vulkan" };

/// The GPU, for the length of one test.
fn gpu_alone() -> Option<(MutexGuard<'static, ()>, (Gpu, AdapterInfo))> {
    static ONE: Mutex<()> = Mutex::new(());
    let turn = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    Some((turn, common::gpu()?))
}

fn on_gpu(options: EngineOptions) -> anyhow::Result<Engine> {
    runtime::engine(Some(GPU), "runtime-gpu", &toy::gguf(), options)
}

/// The engine's answer to a user who says `content`.
fn say(engine: &mut Engine, content: &str) -> anyhow::Result<String> {
    let (prompt, params) = planned(engine, &saying(content));
    engine.generate(&prompt, params)
}

#[test]
fn greedy_text_is_what_the_resident_engine_says() {
    let Some((_turn, gpu)) = gpu_alone() else { return };
    let mut ours = on_gpu(EngineOptions::default()).unwrap();
    let mut resident = common::engine(BackendChoice::Webgpu, gpu);
    assert_eq!(load(&mut resident, &HostProfile::WASM, &[&toy::gguf()], json!({})).0.unwrap().backend, "webgpu");
    // `chat` says "hi"; the second prompt is fed in several groups.
    let long = "tell me more ".repeat(60);
    let short_answer = chat(&mut resident).unwrap();
    let long_answer = ask(&mut resident, &saying(&long), &mut |_| Ok(()), false).unwrap();
    for (content, theirs) in [("hi", short_answer), (long.as_str(), long_answer)] {
        let theirs = theirs["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(!theirs.is_empty());
        assert_eq!(say(&mut ours, content).unwrap(), theirs);
    }
}

#[test]
fn regression_a_named_gpu_is_used_reported_and_measured() {
    // regression: a build for the GPU ran every operation through the host, or on the CPU.
    let Some((_turn, _)) = gpu_alone() else { return };
    let mut engine = on_gpu(EngineOptions::default()).unwrap();
    assert_eq!(engine.last_device_usage(), DeviceUsage::default(), "nothing ran yet");
    say(&mut engine, "hi").unwrap();
    let usage = engine.last_device_usage();
    assert!(usage.gpu_peak_bytes.is_some_and(|bytes| bytes > 0), "{usage:?}");
    // `None` where the adapter has no timestamp queries.
    assert!(usage.gpu_busy_ms.is_none_or(|ms| ms > 0.0), "{usage:?}");

    let report = engine.device_report();
    assert_eq!((report.device.as_str(), engine.device()), (GPU, GPU));
    assert!(report.adapter.is_some() && report.reason.as_ref().is_some_and(|r| r.contains("BFI_BACKEND")), "{report:?}");
    let on: Vec<_> = report.features.iter().map(|f| (f.name, f.on, f.reason.is_none())).collect();
    assert_eq!(on, [("speculation", false, false), ("prefix_cache", true, true), ("embeddings", false, false)]);
}

#[test]
fn what_the_gpu_cannot_do_is_an_error_and_never_another_device() {
    let Some((_turn, _)) = gpu_alone() else { return };
    let spec_lookup = Some(SpecLookup::default());
    let spec_draft = Some(SpecDraft { path: "draft.gguf".into(), draft_len: 4 });
    for options in [EngineOptions { spec_lookup, ..Default::default() }, EngineOptions { spec_draft, ..Default::default() }] {
        let refused = on_gpu(options).err().expect("speculation was asked for").to_string();
        assert!(refused.contains("no batched verify"), "{refused}");
    }
    let mut engine = on_gpu(EngineOptions::default()).unwrap();
    assert!(engine.set_spec_lookup(spec_lookup).is_err());
    assert!(engine.options().spec_lookup.is_none(), "unchanged");
    engine.set_spec_lookup(None).unwrap();
    assert!(engine.embed("hi").is_err());
    say(&mut engine, "hi").expect("a refused embedding gives the sequence back");

    let refused = |name, file: Vec<u8>| runtime::engine(Some(GPU), name, &file, EngineOptions::default()).err().unwrap().to_string();
    let family = refused("runtime-llama", toy::gguf_of("llama", TYPE_F32));
    assert!(family.contains("'llama'") && family.contains("qwen3"), "{family}");
    let packed = refused("runtime-q4_0", toy::gguf_of("qwen3", TYPE_Q4_0));
    assert!(packed.starts_with("unsupported_type: ") && packed.contains("Q4_0"), "{packed}");
}

#[test]
fn a_finished_sequence_is_restored_from_the_prefix_cache() {
    let Some((_turn, _)) = gpu_alone() else { return };
    let mut engine = on_gpu(EngineOptions::default()).unwrap();
    let first = say(&mut engine, "hi").unwrap();
    assert!(engine.prefix_cache_bytes() > 0);
    let before = engine.forwarded_tokens();
    assert_eq!(say(&mut engine, "hi").unwrap(), first);
    assert_eq!(engine.forwarded_tokens() - before, 1, "rewound to the prompt: one token for its logits");

    // Without room for it nothing is read back, and the prompt is computed again.
    let mut uncached = on_gpu(EngineOptions { prefix_cache_bytes: 0, ..Default::default() }).unwrap();
    assert_eq!(say(&mut uncached, "hi").unwrap(), first);
    let once = uncached.forwarded_tokens();
    assert_eq!(say(&mut uncached, "hi").unwrap(), first);
    assert_eq!((uncached.forwarded_tokens(), uncached.prefix_cache_bytes()), (2 * once, 0));
}

#[test]
fn an_aborted_request_gives_the_sequence_back() {
    let Some((_turn, _)) = gpu_alone() else { return };
    let want = say(&mut on_gpu(EngineOptions::default()).unwrap(), "and then").unwrap();
    let mut engine = on_gpu(EngineOptions::default()).unwrap();
    let (prompt, params) = planned(&engine, &saying("hi"));
    engine.generate_events(&prompt, params.clone(), |_| ControlFlow::Break(())).unwrap();
    assert_eq!(engine.last_generated_tokens(), 0, "stopped at the prompt");
    engine.generate_stream(&prompt, params, |_| ControlFlow::Break(())).unwrap();
    assert_eq!(say(&mut engine, "and then").unwrap(), want);
}

#[test]
fn a_request_that_runs_out_of_memory_fails_alone() {
    let Some((_turn, (gpu, _))) = gpu_alone() else { return };
    let mut engine = on_gpu(EngineOptions::default()).unwrap();
    let want = say(&mut engine, "hi").unwrap();
    engine.clear_prefix_cache();
    // While the prompt is computed, and at a later token.
    for succeed in [0, 2] {
        gpu.run_out_of_memory(Some(("forward", succeed)));
        let failed = say(&mut engine, "hi");
        gpu.run_out_of_memory(None);
        let failed = failed.expect_err("no memory").to_string();
        assert!(failed.starts_with("gpu_out_of_memory: "), "{failed}");
        assert_eq!(engine.prefix_cache_bytes(), 0, "nothing of it is kept");
        assert_eq!(say(&mut engine, "hi").unwrap(), want, "the next request has the sequence");
        engine.clear_prefix_cache();
    }
}

#[test]
fn an_answer_the_gpu_has_no_memory_to_cache_is_still_the_answer() {
    let Some((_turn, (gpu, _))) = gpu_alone() else { return };
    let mut engine = on_gpu(EngineOptions::default()).unwrap();
    // The first tensor of the sequence, and a later one.
    for succeed in [0, 1] {
        gpu.run_out_of_memory(Some(("KV snapshot", succeed)));
        let uncached = say(&mut engine, "hi");
        gpu.run_out_of_memory(None);
        let uncached = uncached.expect("the answer");
        assert_eq!(engine.prefix_cache_bytes(), 0, "nothing of it is kept");
        assert_eq!(say(&mut engine, "hi").unwrap(), uncached);
        assert!(engine.prefix_cache_bytes() > 0, "the next one is cached");
        engine.clear_prefix_cache();
    }
}

#[test]
fn regression_the_resident_engine_says_a_decode_ran_out_of_memory() {
    // regression: the device only recorded it, and the turn went on from garbage logits.
    let Some((_turn, (gpu, facts))) = gpu_alone() else { return };
    let mut resident = common::engine(BackendChoice::Webgpu, (gpu.clone(), facts));
    load(&mut resident, &HostProfile::WASM, &[&toy::gguf()], json!({})).0.unwrap();
    gpu.run_out_of_memory(Some(("forward", 1)));
    let failed = chat(&mut resident);
    gpu.run_out_of_memory(None);
    let failed = failed.expect_err("no memory").to_string();
    assert!(failed.starts_with("gpu_out_of_memory: "), "{failed}");
    chat(&mut resident).expect("the next turn");
}

#[test]
fn a_batch_takes_the_one_sequence_in_turns() {
    let Some((_turn, _)) = gpu_alone() else { return };
    let mut engine = on_gpu(EngineOptions::default()).unwrap();
    let contents = ["hi", "and then", "hi"];
    let want = contents.map(|content| say(&mut engine, content).unwrap());
    let (_, params) = planned(&engine, &saying("hi"));
    let prompts = contents.map(|content| planned(&engine, &saying(content)).0);
    let got = engine.generate_batch(&prompts.each_ref().map(String::as_str), params).unwrap();
    assert_eq!(got, want);
    assert!(engine.last_device_usage().gpu_peak_bytes.is_some());
}
