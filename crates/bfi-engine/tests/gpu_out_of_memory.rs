//! A GPU that runs out of memory during a load: the error says so, everything the load placed
//! is freed, and the engine takes the next file. In a process of its own and one test at a
//! time ([`alone`]), because the failures are injected into the process's one device.

mod common;
mod toy;

use std::sync::{Mutex, MutexGuard, PoisonError};

use bfi_core::resident::Gpu;
use bfi_engine::{BackendChoice, HostProfile};
use common::{chat, engine, gpu, load, load_unsettled};
use serde_json::json;

const PROFILE: HostProfile = HostProfile::WASM;

/// Held for a whole test: the next one waits.
fn alone() -> MutexGuard<'static, ()> {
    static DEVICE: Mutex<()> = Mutex::new(());
    DEVICE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn reserved(gpu: &Gpu) -> u64 {
    gpu.memory().expect("sampled by the first load").reserved_bytes
}

#[test]
fn regression_a_full_gpu_is_gpu_out_of_memory_and_the_load_gives_everything_back() {
    let _device = alone();
    // regression: it was `load_failed`, as for a file the GPU cannot run, which a host
    // remembers instead of trying the GPU again.
    let Some((device, facts)) = gpu() else { return };
    let file = toy::gguf();
    let opened = (device.clone(), facts);

    // `auto` too: its fallback is decided by the header, not by a load that fails later.
    for choice in [BackendChoice::Webgpu, BackendChoice::Auto] {
        let mut on_gpu = engine(choice, opened.clone());
        // The header and some tensors are placed, then an upload fails; or all are, then the
        // assembly; or no KV cache fits at any context.
        for (step, succeed) in [("weight upload", 3), ("assemble", 0), ("KV cache", 0)] {
            // The host's steps after a refusal: the CPU now, the GPU later.
            let on_cpu = load(&mut engine(BackendChoice::Cpu, opened.clone()), &PROFILE, &[&file], json!({})).0;
            assert_eq!(on_cpu.unwrap().backend, "cpu");
            assert_eq!(load(&mut on_gpu, &PROFILE, &[&file], json!({})).0.unwrap().backend, "webgpu");
            chat(&mut on_gpu).unwrap();
            on_gpu.unload();

            let empty = reserved(&device);
            device.reset_peak_memory();
            device.run_out_of_memory(Some((step, succeed)));
            let refused = load(&mut on_gpu, &PROFILE, &[&file], json!({})).0;
            device.run_out_of_memory(None);
            let refused = refused.unwrap_err().to_string();
            assert!(refused.starts_with("gpu_out_of_memory: ") && refused.contains(step), "{step}: {refused}");
            assert!(device.memory().unwrap().peak_reserved_bytes > empty, "{step}: something was placed");
            assert!(reserved(&device) <= empty, "{step}: {} bytes kept, {empty} before", reserved(&device));
        }
        assert_eq!(load(&mut on_gpu, &PROFILE, &[&file], json!({})).0.unwrap().backend, "webgpu");
    }
}

#[test]
fn regression_a_load_that_unload_ends_gives_its_memory_back() {
    let _device = alone();
    // regression: the unused memory was released while the model still held all of it.
    let Some((device, facts)) = gpu() else { return };
    let file = toy::gguf();
    let mut on_gpu = engine(BackendChoice::Webgpu, (device.clone(), facts));
    load(&mut on_gpu, &PROFILE, &[&file], json!({})).0.unwrap();
    on_gpu.unload();
    let empty = reserved(&device);
    let ended = load_unsettled(&mut on_gpu, &PROFILE, &[&file], json!({})).0;
    assert!(reserved(&device) > empty, "the model is on the GPU");
    on_gpu.unload();
    assert_eq!(on_gpu.finish_load(ended).unwrap_err().to_string(), "aborted");
    assert!(reserved(&device) <= empty, "{} bytes kept, {empty} before", reserved(&device));
}

/// Free memory CubeCL keeps for the next step, as it keeps a buffer it got no memory for.
const KEPT: u64 = 64 << 20;

fn keep_unused(gpu: &Gpu) -> u64 {
    drop(gpu.empty_f32(KEPT as usize / 4));
    reserved(gpu)
}

#[test]
fn regression_a_turn_that_runs_out_of_memory_leaves_no_unusable_buffer_for_the_next() {
    let _device = alone();
    // regression: the buffer whose allocation failed stayed in CubeCL's pool and was handed
    // out again, so every later turn failed too.
    let Some((device, facts)) = gpu() else { return };
    let mut on_gpu = engine(BackendChoice::Webgpu, (device.clone(), facts));
    load(&mut on_gpu, &PROFILE, &[&toy::gguf()], json!({})).0.unwrap();
    chat(&mut on_gpu).unwrap();
    // While the prompt is computed, and at a later token.
    for succeed in [0, 2] {
        let kept = keep_unused(&device);
        device.run_out_of_memory(Some(("forward", succeed)));
        let failed = chat(&mut on_gpu);
        device.run_out_of_memory(None);
        let failed = failed.expect_err("no memory").to_string();
        assert!(failed.starts_with("gpu_out_of_memory: "), "{failed}");
        assert!(reserved(&device) + KEPT <= kept, "{} bytes kept of {kept}", reserved(&device));
        chat(&mut on_gpu).expect("the next turn");
    }
}

#[test]
fn regression_an_answer_the_gpu_has_no_memory_to_cache_is_still_the_answer() {
    let _device = alone();
    // regression: the finished answer was lost, and the turn was `gpu_out_of_memory`.
    let Some((device, facts)) = gpu() else { return };
    let mut on_gpu = engine(BackendChoice::Webgpu, (device.clone(), facts));
    load(&mut on_gpu, &PROFILE, &[&toy::gguf()], json!({})).0.unwrap();
    let kept = keep_unused(&device);
    device.run_out_of_memory(Some(("KV snapshot", 0)));
    let uncached = chat(&mut on_gpu);
    device.run_out_of_memory(None);
    let uncached = uncached.expect("the answer");
    let why = uncached["prefixCacheError"].as_str().expect("reported");
    assert!(why.contains("could not be cached") && why.contains("gpu_out_of_memory: "), "{why}");
    assert!(reserved(&device) + KEPT <= kept, "{} bytes kept of {kept}", reserved(&device));

    let next = chat(&mut on_gpu).unwrap();
    assert_eq!(next["choices"], uncached["choices"]);
    assert!(next["prefixCacheError"].is_null() && next["reusedPrefixTokens"] == 0, "{next}");
    assert!(chat(&mut on_gpu).unwrap()["reusedPrefixTokens"].as_u64().unwrap() > 0, "the next one was cached");
}

#[test]
fn regression_a_draft_the_gpu_has_no_room_for_holds_nothing_beside_its_target() {
    let _device = alone();
    // regression: its freed buffers stayed reserved for as long as the target served.
    let Some((device, facts)) = gpu() else { return };
    let file = toy::gguf();
    let mut on_gpu = engine(BackendChoice::Webgpu, (device.clone(), facts));
    device.run_out_of_memory(Some(("weight upload", usize::MAX)));
    load(&mut on_gpu, &PROFILE, &[&file], json!({})).0.unwrap();
    let (_, left) = device.run_out_of_memory(None).unwrap();
    let uploads = usize::MAX - left;
    let before = reserved(&device);

    let options = json!({ "draftModel": { "totalBytes": file.len() } });
    device.run_out_of_memory(Some(("weight upload", uploads + 3)));
    let info = load(&mut on_gpu, &PROFILE, &[&file, &file], options).0;
    device.run_out_of_memory(None);
    let info = info.unwrap().to_json();
    let why = info["draftModel"]["refused"].as_str().expect("the draft is refused");
    assert!(why.starts_with("gpu_out_of_memory: "), "{why}");
    assert!(reserved(&device) <= before, "{} bytes with the refused draft, {before} without", reserved(&device));
    chat(&mut on_gpu).unwrap();
}
