//! A model an `auto` engine loaded on the CPU outlives the GPU. One test, in a process of its
//! own, because the process has one device and it dies here.

mod common;
mod toy;

use bfi_engine::{BackendChoice, HostProfile};
use bfi_gguf::{TYPE_F32, TYPE_Q4_0};
use common::{chat, engine, gpu, load, load_unsettled};
use serde_json::json;

#[test]
fn regression_a_lost_gpu_does_not_end_a_model_on_the_cpu() {
    // regression: the engine asked its device alone, so a GPU that no model used ended the
    // turn, and the model was dropped.
    let Some((device, facts)) = gpu() else { return };
    let mut auto = engine(BackendChoice::Auto, (device.clone(), facts.clone()));
    load(&mut auto, &HostProfile::WASM, &[&toy::gguf_of("qwen3", TYPE_Q4_0)], json!({})).0.unwrap();
    // Two more engines, for after the loss: one with a model, some whose load just failed.
    let packed = toy::gguf_of("qwen3", TYPE_Q4_0);
    let mut unloaded = engine(BackendChoice::Auto, (device.clone(), facts.clone()));
    load(&mut unloaded, &HostProfile::WASM, &[&packed], json!({})).0.unwrap();
    let small = HostProfile { cpu_kv_budget_bytes: 1 << 20, cpu_memory_cap: 1 << 20 };
    let half = |file: &[u8]| file[..file.len() / 2].to_vec();
    // Only the last one was going to the GPU.
    let failures = [
        ("cpu_memory_exceeded: ", &small, packed.clone()),
        ("load_failed: ", &HostProfile::WASM, half(&packed)),
        ("load_failed: ", &HostProfile::WASM, toy::gguf_of("nosuch", TYPE_F32)),
        ("webgpu_unavailable: ", &HostProfile::WASM, half(&toy::gguf())),
    ]
    .map(|(prefix, profile, file)| {
        let mut failing = engine(BackendChoice::Auto, (device.clone(), facts.clone()));
        let failed = load_unsettled(&mut failing, profile, &[&file], json!({})).0;
        (prefix, failing, failed)
    });
    device.destroy_device();
    assert!(bfi_core::resident::block_on(device.drain()).is_err() && device.lost().is_some());
    for _ in 0..2 {
        assert!(!auto.should_stop());
        chat(&mut auto).unwrap();
        assert_eq!(auto.backend(), "cpu");
    }
    let refused = auto.begin_load().err().expect("no load on a lost device").to_string();
    assert!(refused.starts_with("webgpu_unavailable: "), "{refused}");
    // A load replaces the model, also one that is refused.
    assert!(auto.begin_chat().err().unwrap().to_string().starts_with("webgpu_unavailable: "));

    // regression: a file the CPU had no room for, later any other file it refused, was
    // reported as the loss of a GPU that had no part in it.
    for (prefix, mut failing, failed) in failures {
        let own = failing.finish_load(failed).unwrap_err().to_string();
        assert!(own.starts_with(prefix), "{prefix}{own}");
        assert!(failing.begin_load().err().unwrap().to_string().starts_with("webgpu_unavailable: "));
    }

    // Unloading touches nothing on the dead device.
    for engine in [&mut unloaded, &mut auto] {
        engine.unload();
        assert_eq!(engine.backend(), "webgpu");
        assert!(engine.begin_chat().is_err());
    }
}
