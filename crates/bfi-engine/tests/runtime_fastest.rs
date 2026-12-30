//! `BFI_BACKEND=fastest` under `bfi-runtime`'s `Engine`: the CPU with its reason wherever the
//! GPU cannot run or is not real, the measured answer, and the CPU again once the GPU failed.
//! One test, in a process of its own: the backend variable, the cache's path, whether the
//! driver was asked and the device, which dies at the end, are the process's.

mod runtime;
mod toy;

use std::path::{Path, PathBuf};

use bfi_core::resident::{driver_asked, measure_software_adapters, native_adapter, open_native, Gpu};
use bfi_gguf::TYPE_F32;
use bfi_runtime::{check_backend_env, DeviceUsage, Engine, EngineOptions, SpecLookup};
use runtime::planned;
use serde_json::{json, Value};

const GPU: &str = if cfg!(target_os = "macos") { "metal" } else { "vulkan" };

fn load_of(gguf: &[u8], options: EngineOptions) -> Engine {
    runtime::engine(Some("fastest"), "runtime-fastest", gguf, options).expect("never an error")
}

fn load() -> Engine {
    load_of(&toy::gguf(), EngineOptions::default())
}

fn why(engine: &Engine) -> &str {
    engine.device_report().reason.as_deref().expect("a measured choice says why")
}

fn say(engine: &mut Engine) -> anyhow::Result<String> {
    let ask = json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 4, "temperature": 0 });
    let (prompt, params) = planned(engine, &ask);
    engine.generate(&prompt, params)
}

/// The cache's file, with at most the toy's one entry.
struct Cache(PathBuf);

impl Cache {
    fn new() -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
        // Of an earlier run: the file, its locks, and the markers, which would count.
        for left in std::fs::read_dir(dir).unwrap().map(Result::unwrap) {
            if left.file_name().to_string_lossy().starts_with("runtime-fastest-choice.") {
                std::fs::remove_file(left.path()).unwrap();
            }
        }
        let path = dir.join("runtime-fastest-choice.json");
        std::env::set_var("BFI_DEVICE_CACHE", &path);
        Self(path)
    }

    fn entry(&self) -> (String, Value) {
        let all: Value = serde_json::from_slice(&std::fs::read(&self.0).unwrap()).unwrap();
        let all = all.as_object().unwrap();
        assert_eq!(all.len(), 1, "{all:?}");
        all.iter().next().map(|(key, entry)| (key.clone(), entry.clone())).unwrap()
    }

    /// As if a probe had found the GPU 100 times as fast.
    fn gpu_wins(&self, key: &str) {
        let rates = json!({ "cpu": { "prefill": 1.0, "decode": 1.0 }, "gpu": { "prefill": 100.0, "decode": 100.0 } });
        self.write(key, json!({ "measured": { "rates": rates, "cpuLoad": null, "at": 1 } }));
    }

    fn write(&self, key: &str, entry: Value) {
        std::fs::write(&self.0, json!({ key: entry }).to_string()).unwrap();
    }
}

#[test]
fn regression_fastest_measures_keeps_the_answer_and_survives_the_gpu() {
    let cache = Cache::new();
    what_needs_no_driver_asks_none();
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the measured choice of bfi-runtime") else { return };
    a_software_adapter_is_never_taken();
    measure_software_adapters();
    let key = a_full_gpu_is_the_cpu_for_a_day(&cache, &gpu);
    a_known_answer_needs_no_probe(&cache, &key);
    a_measured_gpu_that_was_full_comes_back(&cache, &key, &gpu);
    reprobe_measures_once_more(&cache, &key);
    a_gpu_lost_while_serving_is_the_cpu_at_the_next_load(&cache, &key, &gpu);
}

fn what_needs_no_driver_asks_none() {
    let options = EngineOptions { spec_lookup: Some(SpecLookup::default()), ..Default::default() };
    let drafting = load_of(&toy::gguf(), options);
    assert!(drafting.device() == "cpu" && why(&drafting).contains("no batched verify"), "{:?}", drafting.device_report());
    drop(drafting);
    let llama = load_of(&toy::gguf_of("llama", TYPE_F32), EngineOptions::default());
    assert!(llama.device() == "cpu" && why(&llama).contains("'llama'"), "{:?}", llama.device_report());
    check_backend_env().expect("it names no device that could be missing");
    assert!(!driver_asked(), "an adapter or a device was asked for");
}

fn a_software_adapter_is_never_taken() {
    if !native_adapter().unwrap().is_software() {
        return;
    }
    let mut cpu = load();
    assert!(cpu.device() == "cpu" && why(&cpu).contains("software"), "{:?}", cpu.device_report());
    say(&mut cpu).unwrap();
    assert_eq!(cpu.last_device_usage(), DeviceUsage::default());
}

/// Returns the toy's key.
fn a_full_gpu_is_the_cpu_for_a_day(cache: &Cache, gpu: &Gpu) -> String {
    gpu.run_out_of_memory(Some(("weight upload", 0)));
    let mut cpu = load();
    gpu.run_out_of_memory(None);
    assert!(cpu.device() == "cpu" && why(&cpu).contains("gpu_out_of_memory: "), "{:?}", cpu.device_report());
    say(&mut cpu).unwrap();
    let (key, entry) = cache.entry();
    assert!(entry["failed"]["lasting"] == false && entry["measured"].is_null(), "{entry}");
    drop(cpu);
    let again = load();
    assert!(again.device() == "cpu" && why(&again).starts_with("GPU failed before: "), "{:?}", again.device_report());
    key
}

fn a_known_answer_needs_no_probe(cache: &Cache, key: &str) {
    cache.gpu_wins(key);
    let mut engine = load();
    let report = engine.device_report();
    assert!(report.device == GPU && report.adapter.is_some(), "{report:?}");
    assert!(why(&engine).starts_with("probe: 100.0x faster than CPU (GPU 100.0 and CPU 1.0 prompt tokens/s"), "{report:?}");
    say(&mut engine).unwrap();
    assert!(engine.last_device_usage().gpu_peak_bytes.is_some());
    assert!(!engine.outlived_its_gpu());
}

fn a_measured_gpu_that_was_full_comes_back(cache: &Cache, key: &str, gpu: &Gpu) {
    cache.gpu_wins(key);
    gpu.run_out_of_memory(Some(("weight upload", 0)));
    let cpu = load();
    gpu.run_out_of_memory(None);
    assert!(cpu.device() == "cpu" && why(&cpu).contains("gpu_out_of_memory: "), "{:?}", cpu.device_report());
    drop(cpu);
    let (_, mut entry) = cache.entry();
    assert!(entry["measured"].is_object() && entry["failed"].is_object(), "{entry}");
    // Long ago.
    entry["failed"]["at"] = json!(1);
    cache.write(key, entry);
    let back = load();
    assert!(back.device() == GPU && why(&back).starts_with("probe: 100.0x"), "{:?}", back.device_report());
}

fn reprobe_measures_once_more(cache: &Cache, key: &str) {
    let reprobe = || load_of(&toy::gguf(), EngineOptions { reprobe: true, ..Default::default() });
    let mut measured = reprobe();
    // Whichever is faster here, it is not the 100 times of the cache, and it starts empty.
    assert!(why(&measured).starts_with("probe: ") && !why(&measured).contains("CPU 1.0 prompt"), "{:?}", measured.device_report());
    say(&mut measured).expect("the probe gave its sequence back");
    drop(measured);
    cache.gpu_wins(key);
    assert!(why(&reprobe()).starts_with("probe: 100.0x"), "once per model in a process");
}

fn a_gpu_lost_while_serving_is_the_cpu_at_the_next_load(cache: &Cache, key: &str, gpu: &Gpu) {
    cache.gpu_wins(key);
    let mut serving = load();
    assert_eq!(serving.device(), GPU);
    let want = say(&mut serving).expect("a healthy device");
    gpu.destroy_device();
    let lost = say(&mut serving).expect_err("the device is gone").to_string();
    assert!(lost.starts_with("webgpu_unavailable: "), "{lost}");
    assert!(serving.outlived_its_gpu());
    let (_, entry) = cache.entry();
    assert!(entry["failed"]["reason"].as_str().unwrap().contains("lost") && entry["measured"].is_object(), "{entry}");
    drop(serving);

    let mut cpu = load();
    assert!(cpu.device() == "cpu" && why(&cpu).contains("lost"), "{:?}", cpu.device_report());
    assert!(!cpu.outlived_its_gpu());
    assert_eq!(say(&mut cpu).unwrap().is_empty(), want.is_empty(), "it answers");
}
