//! A real device loss under `bfi-runtime`'s `Engine`: every request from then on is
//! `webgpu_unavailable:` and none waits. One test, in a process of its own, because the
//! process has one device and it dies here.

mod runtime;
mod toy;

use bfi_core::resident::open_native;
use bfi_runtime::{DeviceUsage, EngineOptions};
use runtime::{engine, planned};
use serde_json::json;

#[test]
fn a_lost_device_fails_every_later_request() {
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the lost device test of bfi-runtime") else { return };
    let load = || engine(Some("gpu"), "runtime-lost", &toy::gguf(), EngineOptions::default());
    let mut serving = load().unwrap();
    let ask = json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 4, "temperature": 0 });
    let (prompt, params) = planned(&serving, &ask);
    serving.generate(&prompt, params.clone()).expect("a healthy device");

    gpu.destroy_device();
    // The same prompt, which the prefix cache holds, and one it does not.
    for prompt in [prompt.as_str(), "something else", prompt.as_str()] {
        let lost = serving.generate(prompt, params.clone()).expect_err("the device is gone").to_string();
        assert!(lost.starts_with("webgpu_unavailable: "), "{lost}");
        assert_eq!(serving.last_device_usage(), DeviceUsage::default(), "not measured");
    }
    let refused = load().err().expect("no device to load on").to_string();
    assert!(refused.starts_with("BFI_BACKEND=gpu: ") && refused.contains("lost"), "{refused}");
}
