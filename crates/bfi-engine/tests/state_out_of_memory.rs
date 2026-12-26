//! A machine without memory for a sequence state: a load ends in an error, and a cached
//! prefix that cannot be restored, or a sequence that cannot be copied into the cache, is
//! one the answer names. Its allocator refuses, so before the fix each case here ended the
//! process. The forward pass's own buffers are not covered: they stay under the limits set.

// The GPU half of it is not used here.
#[allow(dead_code)]
mod common;
mod toy;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, Once, PoisonError};

use bfi_core::Tensor;
use bfi_engine::{error, BackendChoice, EngineState, HostProfile, Kind};
use bfi_models::{Logits, SeqState};
use bfi_prefix::PrefixCache;
use bfi_runtime::{Engine, SampleParams};
use common::{ask, chat, load, saying};
use serde_json::{json, Value};

/// One K or V tensor of the toy: 4,096 tokens of 64 f32. Nothing else here is as large.
const CACHE: usize = 1 << 20;
/// One K or V tensor of 1,024 of its tokens: a page, or less than `long()` fills.
const COPY: usize = CACHE / 4;

/// The system's allocator, refusing `REFUSED` bytes and more.
struct Refusing;
static REFUSED: AtomicUsize = AtomicUsize::new(usize::MAX);

unsafe impl GlobalAlloc for Refusing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= REFUSED.load(Ordering::Relaxed) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= REFUSED.load(Ordering::Relaxed) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Refusing = Refusing;

/// `run` without the memory for `least` bytes at once.
fn refusing<T>(least: usize, run: impl FnOnce() -> T) -> T {
    /// Ends it when `run` panics too: the message of that panic may need the memory.
    struct Until;
    impl Drop for Until {
        fn drop(&mut self) {
            REFUSED.store(usize::MAX, Ordering::Relaxed);
        }
    }
    let _until = Until;
    REFUSED.store(least, Ordering::Relaxed);
    run()
}

/// `run` without the memory for a K or V tensor.
fn starved<T>(run: impl FnOnce() -> T) -> T {
    refusing(CACHE, run)
}

fn cpu_engine() -> EngineState {
    EngineState::new(BackendChoice::Cpu.open(|| unreachable!("no GPU is asked for")).unwrap())
}

/// A request of over 1,024 tokens, one a byte.
fn long() -> Value {
    saying(&"a long message ".repeat(80))
}

fn reused(answer: &Value) -> u64 {
    answer["reusedPrefixTokens"].as_u64().unwrap()
}

/// Held for a whole test: the allocator is the process's.
fn alone() -> MutexGuard<'static, ()> {
    static ALLOCATIONS: Mutex<()> = Mutex::new(());
    let alone = ALLOCATIONS.lock().unwrap_or_else(PoisonError::into_inner);
    set_up();
    alone
}

/// One answer, for what a process makes once, whichever test is its first: compiling the
/// pre-tokenizers takes 320,000 bytes at once (`regex-automata`'s table of UTF-8 states),
/// more than `COPY` for any prompt, and that is no state's memory.
fn set_up() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let mut engine = cpu_engine();
        load(&mut engine, &HostProfile::WASM, &[&toy::gguf()], json!({ "kvDtype": "f32" })).0.unwrap();
        chat(&mut engine).unwrap();
    });
}

#[test]
fn regression_the_engine_reports_a_state_or_a_prefix_it_has_no_memory_for() {
    let _alone = alone();
    let file = toy::gguf();
    for page_tokens in [0, 8] {
        let mut engine = cpu_engine();
        let mut open = || load(&mut engine, &HostProfile::WASM, &[&file], json!({ "kvDtype": "f32", "kvPageTokens": page_tokens })).0;
        let refused = starved(&mut open).unwrap_err().to_string();
        assert!(refused.starts_with("load_failed: a context of 4096 tokens needs 4194304 bytes"), "{refused}");
        assert_eq!(open().unwrap().context_tokens, 4096, "the next load works");

        let first = chat(&mut engine).unwrap();
        let hit = chat(&mut engine).unwrap();
        assert!(hit["reusedPrefixTokens"].as_u64().unwrap() > 0 && hit["prefixCacheError"].is_null(), "{hit}");
        let missed = starved(|| chat(&mut engine)).unwrap();
        assert_eq!(missed["reusedPrefixTokens"], 0);
        let why = missed["prefixCacheError"].as_str().expect("reported");
        assert!(why.contains("cached tokens could not be restored: 1048576 bytes could not be allocated"), "{why}");
        assert_eq!(missed["choices"], first["choices"], "the same answer");
        let again = chat(&mut engine).unwrap();
        assert!(again["reusedPrefixTokens"].as_u64().unwrap() > 0 && again["prefixCacheError"].is_null(), "{again}");
    }
}

#[test]
fn regression_a_turn_with_no_memory_for_a_state_at_all_is_the_typed_error() {
    let _alone = alone();
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("toy-state.gguf");
    std::fs::write(&path, toy::gguf()).unwrap();
    let mut engine = Engine::load(&path).unwrap();
    let greedy = || SampleParams { max_tokens: 4, temperature: 0.0, ..SampleParams::default() };
    let first = engine.generate("hello there", greedy()).unwrap();
    // Neither the cached prefix nor a new state can be had.
    let refused = starved(|| engine.generate("hello there", greedy())).unwrap_err().to_string();
    assert!(refused.starts_with("a context of 4096 tokens needs 4194304 bytes"), "{refused}");
    assert_eq!(engine.generate("hello there", greedy()).unwrap(), first, "and the process goes on");
}

#[test]
fn regression_a_sequence_with_no_memory_for_its_copy_is_answered_and_not_cached() {
    let _alone = alone();
    let file = toy::gguf();
    let long = long();
    for page_tokens in [0, 1024] {
        let mut engine = cpu_engine();
        load(&mut engine, &HostProfile::WASM, &[&file], json!({ "kvDtype": "f32", "kvPageTokens": page_tokens })).0.unwrap();
        let mut turn = || ask(&mut engine, &long, &mut |_| Ok(()), false).unwrap();
        let uncached = refusing(COPY, &mut turn);
        let why = uncached["prefixCacheError"].as_str().expect("reported");
        assert!(why.contains("tokens could not be cached: no memory for a copy of "), "{why}");
        let next = turn();
        assert_eq!((reused(&uncached), reused(&next)), (0, 0), "nothing was cached");
        assert!(next["prefixCacheError"].is_null(), "{next}");
        assert_eq!(next["choices"], uncached["choices"], "the same answer");
        assert!(reused(&turn()) > 0, "cached once there is memory");
    }
}

#[test]
fn regression_a_refusal_is_not_lost_when_the_turn_fails_too() {
    let _alone = alone();
    let mut engine = cpu_engine();
    load(&mut engine, &HostProfile::WASM, &[&toy::gguf()], json!({ "kvDtype": "f32" })).0.unwrap();
    chat(&mut engine).unwrap();
    const WHY: &str = "cached tokens could not be restored: 1048576 bytes could not be allocated";

    let mut streamed = saying("hi");
    streamed["stream"] = json!(true);
    let mut closed = |_: &str| Err(error(Kind::Engine, "the host's sink is closed"));
    let failed = starved(|| ask(&mut engine, &streamed, &mut closed, false)).unwrap_err().to_string();
    assert!(failed.starts_with("engine_error: the host's sink is closed (") && failed.contains(WHY), "{failed}");

    // An aborted turn's message is one word, so its refusal is in the next result: not in the
    // error of a request that never came to the cache.
    let aborted = starved(|| ask(&mut engine, &saying("hi"), &mut |_| Ok(()), true)).unwrap_err().to_string();
    assert_eq!(aborted, "aborted");
    let invalid = ask(&mut engine, &json!({ "messages": 1 }), &mut |_| Ok(()), false).unwrap_err();
    assert!(invalid.kind == Kind::InvalidRequest && !invalid.to_string().contains("cached"), "{invalid}");
    let next = chat(&mut engine).unwrap();
    assert!(next["prefixCacheError"].as_str().is_some_and(|why| why.contains(WHY)), "{next}");
    assert!(chat(&mut engine).unwrap()["prefixCacheError"].is_null(), "once");
}

#[test]
fn regression_the_copies_of_a_recurrent_memory_are_refused_and_not_fatal() {
    let _alone = alone();
    let tokens = [1, 2, 3];
    let rows = || vec![Tensor::f32(vec![4, 1, 2], vec![1.0; 8])];
    let memory = Tensor::f32(vec![1, COPY / 4], vec![0.5; COPY / 4]);
    let state = SeqState::from_host(tokens.len(), rows(), rows(), vec![Some(memory)]);
    let logits = Logits { values: vec![0.5] };
    let mut cache = PrefixCache::new(1 << 24);

    let refused = refusing(COPY, || state.checkpoint().err()).expect("refused").to_string();
    assert_eq!(refused, "no memory for a checkpoint of the sequence");
    refusing(COPY, || cache.insert_copy(&tokens, &state, &logits));
    assert!(cache.is_empty());
    let bytes = state.snapshot_bytes(tokens.len());
    assert_eq!(cache.take_refusal().unwrap(), format!("3 tokens could not be cached: no memory for a copy of {bytes} bytes"));

    cache.insert_copy(&tokens, &state, &logits);
    let hit = cache.lookup(&tokens).expect("cached");
    assert!(refusing(COPY, || cache.restore(hit)).is_none());
    let why = cache.take_refusal().unwrap();
    assert!(why.starts_with(&format!("3 cached tokens could not be restored: {COPY} bytes could not be allocated")), "{why}");
    assert!(cache.restore(hit).is_some() && state.checkpoint().is_ok(), "with memory again");
}

#[test]
fn regression_a_page_without_memory_says_that_the_rest_is_not_cached_either() {
    let _alone = alone();
    // Pages of two tokens, each a copy of COPY bytes of K and of V.
    let rows = || vec![Tensor::f32(vec![7, 1, COPY / 8], vec![1.0; 7 * COPY / 8])];
    let state = SeqState::from_host(7, rows(), rows(), vec![None]);
    let mut cache = PrefixCache::with_page_tokens(1 << 24, 2);
    refusing(COPY, || cache.insert_copy(&[1, 2, 3, 4, 5, 6, 7], &state, &Logits { values: vec![0.5] }));
    let bytes = 2 * COPY;
    let want = format!("6 tokens could not be cached: no memory for the first page of them, a copy of {bytes} bytes");
    assert_eq!((cache.page_count(), cache.take_refusal()), (0, Some(want)));
}
