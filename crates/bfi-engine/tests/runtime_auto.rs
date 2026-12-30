//! A build with the GPU engine whose user asked for no GPU: `bfi-runtime`'s `Engine` runs on
//! the CPU and no driver is asked for anything. In a process of its own, where nothing else
//! opens the GPU.

mod runtime;
mod toy;

use bfi_core::resident::driver_asked;
use bfi_runtime::{check_backend_env, DeviceUsage, EngineOptions, SpecLookup};
use runtime::{engine, planned};
use serde_json::json;

#[test]
fn regression_auto_and_cpu_open_no_gpu() {
    let ask = json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 4, "temperature": 0 });
    let answers = [None, Some("auto"), Some("cpu")].map(|backend| {
        // Speculation runs here, as before.
        let options = EngineOptions { spec_lookup: Some(SpecLookup::default()), ..Default::default() };
        let mut cpu = engine(backend, "runtime-auto", &toy::gguf(), options).unwrap();
        check_backend_env().unwrap();
        let (prompt, params) = planned(&cpu, &ask);
        let text = cpu.generate(&prompt, params).unwrap();
        assert_eq!(cpu.device(), "cpu");
        assert_eq!(cpu.last_device_usage(), DeviceUsage::default(), "None, never 0");
        let report = cpu.device_report();
        assert!(report.adapter.is_none() && report.features.iter().any(|f| f.name == "speculation" && f.on), "{report:?}");
        text
    });
    assert!(answers.iter().all(|text| *text == answers[0]));
    assert!(!driver_asked(), "an adapter or a device was asked for");
}
