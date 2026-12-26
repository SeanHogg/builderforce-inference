//! A machine without memory for a sequence state: a load ends in an error, and a cached
//! prefix that cannot be restored is a miss the answer names. Its allocator refuses, so
//! before the fix each case here ended the process.

// The GPU half of it is not used here.
#[allow(dead_code)]
mod common;
mod toy;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use bfi_engine::{BackendChoice, EngineState, HostProfile};
use bfi_runtime::{Engine, SampleParams};
use common::{chat, load};
use serde_json::json;

/// One K or V tensor of the toy: 4,096 tokens of 64 f32. Nothing else here is as large.
const CACHE: usize = 1 << 20;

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

/// `run` without the memory for a K or V tensor.
fn starved<T>(run: impl FnOnce() -> T) -> T {
    REFUSED.store(CACHE, Ordering::Relaxed);
    let out = run();
    REFUSED.store(usize::MAX, Ordering::Relaxed);
    out
}

/// Held for a whole test: the allocator is the process's.
fn alone() -> MutexGuard<'static, ()> {
    static ALLOCATIONS: Mutex<()> = Mutex::new(());
    ALLOCATIONS.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn regression_the_engine_reports_a_state_or_a_prefix_it_has_no_memory_for() {
    let _alone = alone();
    let file = toy::gguf();
    for page_tokens in [0, 8] {
        let mut engine = EngineState::new(BackendChoice::Cpu.open(|| unreachable!("no GPU is asked for")).unwrap());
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
