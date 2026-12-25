//! A model an `auto` engine loaded on the CPU outlives the GPU. One test, in a process of its
//! own, because the process has one device and it dies here.

mod common;
mod toy;

use bfi_engine::{BackendChoice, HostProfile};
use bfi_gguf::TYPE_Q4_0;
use common::{chat, engine, gpu, load};
use serde_json::json;

#[test]
fn regression_a_lost_gpu_does_not_end_a_model_on_the_cpu() {
    // regression: the engine asked its device alone, so a GPU that no model used ended the
    // turn, and the model was dropped.
    let Some((device, facts)) = gpu() else { return };
    let mut auto = engine(BackendChoice::Auto, (device.clone(), facts));
    load(&mut auto, &HostProfile::WASM, &[&toy::gguf_of("qwen3", TYPE_Q4_0)], json!({})).0.unwrap();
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
}
