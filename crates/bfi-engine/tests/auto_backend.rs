//! What an engine with a GPU does with a file its GPU loader refuses by the header: `auto`
//! loads it on the CPU and says why, `webgpu` refuses it.

mod common;
mod toy;
/// The toy with experts of `bfi-runtime`'s tests.
#[allow(dead_code)]
#[path = "../../bfi-runtime/src/fit/header_fixture.rs"]
mod header_fixture;

use bfi_engine::{AdapterInfo, BackendChoice, EngineState, HostProfile, NoGpu};
use bfi_gguf::{TYPE_F32, TYPE_Q4_0, TYPE_Q8_0};
use bfi_models::lora::write_f32_tensors;
use common::{chat, engine, gpu, load};
use serde_json::{json, Value};

const PROFILE: HostProfile = HostProfile::WASM;

/// A rank-1 adapter on the toy's first `q_proj`, whose input is 128 wide.
fn adapter(n_in: usize) -> (Vec<u8>, Value) {
    let bytes = write_f32_tensors(&[
        ("model.layers.0.self_attn.q_proj.lora_A.weight", vec![1, n_in], vec![0.1; n_in]),
        ("model.layers.0.self_attn.q_proj.lora_B.weight", vec![128, 1], vec![0.1; 128]),
    ]);
    let options = json!({ "loraAdapter": { "totalBytes": bytes.len(), "config": { "r": 1 } } });
    (bytes, options)
}

#[test]
fn regression_a_type_the_gpu_refuses_loads_on_the_cpu_under_auto_and_fails_under_webgpu() {
    // regression: `auto` opened the GPU at create, so every Q4 file failed with
    // `unsupported_type` on a machine that has one.
    let file = toy::gguf_of("qwen3", TYPE_Q4_0);
    // Also what crates/bfi-node/test loads.
    std::fs::write(std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("toy-q4_0.gguf"), &file).unwrap();
    let Some(gpu) = gpu() else { return };

    let mut explicit = engine(BackendChoice::Webgpu, gpu.clone());
    let refused = load(&mut explicit, &PROFILE, &[&file], json!({})).0.unwrap_err().to_string();
    assert!(refused.starts_with("unsupported_type: ") && refused.contains("Q4_0"), "{refused}");

    let mut auto = engine(BackendChoice::Auto, gpu);
    assert_eq!(auto.backend(), "webgpu");
    let (info, read) = load(&mut auto, &PROFILE, &[&file], json!({}));
    let info = info.unwrap().to_json();
    assert_eq!((&info["backend"], &info["fallback"]["code"]), (&json!("cpu"), &json!("unsupported_type")));
    assert!(refused.ends_with(info["fallback"]["detail"].as_str().unwrap()), "{info} is the refusal {refused}");
    assert_eq!(read, file.len(), "the source is read once");
    assert_eq!(auto.backend(), "cpu");
    assert_eq!(chat(&mut auto).unwrap()["usage"]["completion_tokens"], 4);

    // The next file may use the GPU, which stayed open.
    let info = load(&mut auto, &PROFILE, &[&toy::gguf()], json!({})).0.unwrap().to_json();
    assert_eq!((&info["backend"], info.get("fallback")), (&json!("webgpu"), None));
    assert_eq!(auto.backend(), "webgpu");
    chat(&mut auto).unwrap();
}

#[test]
fn a_model_read_from_its_file_goes_where_its_stream_would() {
    let Some(gpu) = gpu() else { return };
    let mut auto = engine(BackendChoice::Auto, gpu);
    let at = |name: &str, file: &[u8]| {
        let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        std::fs::write(&path, file).unwrap();
        path.to_str().unwrap().to_string()
    };
    for (name, ty, backend) in [("auto-f32.gguf", TYPE_F32, "webgpu"), ("auto-q4_0.gguf", TYPE_Q4_0, "cpu")] {
        let file = toy::gguf_of("qwen3", ty);
        let options = json!({ "modelPath": at(name, &file) });
        let mut run = |options| {
            let info = load(&mut auto, &PROFILE, &[&file], options).0.unwrap().to_json();
            (info, chat(&mut auto).unwrap()["choices"].clone())
        };
        let streamed = run(json!({}));
        assert_eq!(streamed.0["backend"], backend, "{name}");
        assert_eq!(run(options), streamed, "{name}");
    }

    // A family of the CPU's alone, its experts read from the file it was given before the choice.
    let file = header_fixture::moe_gguf();
    let options = json!({ "modelPath": at("auto-moe.gguf", &file), "expertMemory": "1MiB" });
    let info = load(&mut auto, &PROFILE, &[&file], options).0.unwrap().to_json();
    assert_eq!((&info["backend"], &info["fallback"]["code"]), (&json!("cpu"), &json!("unsupported_architecture")));
    assert_eq!((&info["experts"]["memory"], &info["experts"]["budgetBytes"]), (&json!("paged"), &json!(1 << 20)));
}

#[test]
fn regression_native_packed_k_requires_an_explicit_gpu_for_targets_and_drafts() {
    let Some(gpu) = gpu() else { return };
    for ty in [bfi_gguf::TYPE_Q4_K, bfi_gguf::TYPE_Q6_K] {
        let file = toy::gguf_of("qwen3", ty);
        let mut explicit = engine(BackendChoice::Webgpu, gpu.clone());
        let info = load(&mut explicit, &PROFILE, &[&file], json!({})).0.unwrap().to_json();
        assert_eq!(info["backend"], "webgpu");
        assert!(info.get("fallback").is_none());
        assert_eq!(chat(&mut explicit).unwrap()["usage"]["completion_tokens"], 4);

        let mut auto = engine(BackendChoice::Auto, gpu.clone());
        let info = load(&mut auto, &PROFILE, &[&file], json!({})).0.unwrap().to_json();
        assert_eq!(info["backend"], "cpu");
        assert_eq!(info["fallback"]["code"], "gpu_opt_in");
        let why = info["fallback"]["detail"].as_str().unwrap();
        assert!(why.contains(bfi_gguf::lookup_type(ty).unwrap().name), "{why}");

        let opts = json!({ "draftModel": { "totalBytes": file.len() } });
        let info = load(&mut auto, &PROFILE, &[&toy::gguf(), &file], opts).0.unwrap().to_json();
        assert_eq!(info["backend"], "webgpu");
        assert!(info["draftModel"]["refused"].as_str().unwrap().contains("explicitly"), "{info}");
    }
}

#[test]
fn regression_auto_reports_gpu_draft_refusals_before_packed_k_policy() {
    let Some((gpu, facts)) = gpu() else { return };
    let target = toy::gguf_of("qwen3", TYPE_Q8_0);
    for (arch, limit, expected) in [
        ("nosuch", facts.max_buffer_bytes, "not supported"),
        ("qwen3", 131071.0, "gpu_buffer_limit:"),
    ] {
        let draft = toy::gguf_of(arch, bfi_gguf::TYPE_Q4_K);
        let adapter = AdapterInfo { max_buffer_bytes: limit, ..facts.clone() };
        let mut auto = engine(BackendChoice::Auto, (gpu.clone(), adapter));
        let opts = json!({ "draftModel": { "totalBytes": draft.len() } });
        let info = load(&mut auto, &PROFILE, &[&target, &draft], opts).0.unwrap().to_json();
        assert_eq!(info["backend"], "webgpu");
        let refusal = info["draftModel"]["refused"].as_str().unwrap();
        assert!(refusal.contains(expected) && !refusal.contains("explicitly"), "{refusal}");
    }
}

#[test]
fn unload_gives_the_opened_backend_again() {
    let Some(gpu) = gpu() else { return };
    let mut auto = engine(BackendChoice::Auto, gpu);
    load(&mut auto, &PROFILE, &[&toy::gguf_of("qwen3", TYPE_Q4_0)], json!({})).0.unwrap();
    assert_eq!(auto.backend(), "cpu");
    auto.unload();
    assert_eq!(auto.backend(), "webgpu");
}

#[test]
fn a_file_too_big_for_the_cpu_is_refused_at_its_header_with_both_reasons() {
    let Some(gpu) = gpu() else { return };
    let file = toy::gguf_of("qwen3", TYPE_Q4_0);
    let small = HostProfile { cpu_kv_budget_bytes: 1 << 20, cpu_memory_cap: 1 << 20 };
    let (refused, read) = load(&mut engine(BackendChoice::Auto, gpu), &small, &[&file], json!({}));
    let refused = refused.unwrap_err().to_string();
    assert!(refused.starts_with("cpu_memory_exceeded: "), "{refused}");
    assert!(refused.contains("the GPU does not take this file: ") && refused.contains("Q4_0"), "{refused}");
    assert!(read * 2 < file.len(), "refused after {read} of {} bytes", file.len());
}

#[test]
fn a_family_neither_backend_has_is_the_cpus_error() {
    let Some(gpu) = gpu() else { return };
    let file = toy::gguf_of("nosuch", TYPE_F32);
    let refused = load(&mut engine(BackendChoice::Auto, gpu), &PROFILE, &[&file], json!({})).0.unwrap_err().to_string();
    assert!(refused.starts_with("load_failed: architecture 'nosuch' is not supported by the CPU engine"), "{refused}");
    assert!(refused.contains("not supported by the WebGPU engine"), "{refused}");
}

#[test]
fn regression_a_matrix_over_the_devices_buffer_limit_goes_to_the_cpu_under_auto() {
    // regression: only merged adapter targets were compared with the limit, so the load
    // failed at that matrix's upload, too late for the CPU to take the file.
    let Some((gpu, facts)) = gpu() else { return };
    let file = toy::gguf();
    // The toy's largest matrices are 128 x 256 f32.
    let largest = 128.0 * 256.0 * 4.0;
    let limited = |bytes| (gpu.clone(), AdapterInfo { max_buffer_bytes: bytes, max_binding_bytes: bytes, ..facts.clone() });

    let info = load(&mut engine(BackendChoice::Auto, limited(largest)), &PROFILE, &[&file], json!({})).0.unwrap().to_json();
    assert_eq!((&info["backend"], info.get("fallback")), (&json!("webgpu"), None), "at the limit");

    let info = load(&mut engine(BackendChoice::Auto, limited(largest - 1.0)), &PROFILE, &[&file], json!({})).0.unwrap().to_json();
    assert_eq!((&info["backend"], &info["fallback"]["code"]), (&json!("cpu"), &json!("gpu_buffer_limit")));
    let detail = info["fallback"]["detail"].as_str().unwrap();
    assert!(detail.contains("131072-byte") && !detail.contains("backend"), "no advice for another engine: {detail}");

    let mut explicit = engine(BackendChoice::Webgpu, limited(largest - 1.0));
    let (refused, read) = load(&mut explicit, &PROFILE, &[&file], json!({}));
    let refused = refused.unwrap_err().to_string();
    assert!(refused.starts_with("gpu_buffer_limit: ") && refused.contains("backend 'cpu' or 'auto'"), "{refused}");
    assert!(read * 2 < file.len(), "refused after {read} of {} bytes", file.len());
}

#[test]
fn regression_a_cpu_that_has_no_room_does_not_advise_the_gpu_that_refused_the_file() {
    let Some(gpu) = gpu() else { return };
    let small = HostProfile { cpu_kv_budget_bytes: 1 << 20, cpu_memory_cap: 1 << 20 };
    let file = toy::gguf_of("qwen3", TYPE_Q4_0);
    let refused = load(&mut engine(BackendChoice::Auto, gpu), &small, &[&file], json!({})).0.unwrap_err().to_string();
    assert!(refused.contains("lower kvBudgetBytes") && !refused.contains("use the GPU"), "{refused}");
}

#[test]
fn regression_a_cpu_refusal_names_a_gpu_that_did_not_open_and_not_a_missing_one() {
    // regression: the reason went only into a loaded model's info, so a user whose GPU had
    // failed was told that the CPU has too little memory and nothing else.
    let small = HostProfile { cpu_kv_budget_bytes: 1 << 20, cpu_memory_cap: 1 << 20 };
    let file = toy::gguf();
    let refused = |why: NoGpu| {
        let mut auto = EngineState::new(BackendChoice::Auto.without_gpu(why).unwrap());
        load(&mut auto, &small, &[&file], json!({})).0.unwrap_err().to_string()
    };
    let missing = refused(NoGpu::Missing("no adapter".into()));
    assert!(missing.starts_with("cpu_memory_exceeded: ") && !missing.contains("GPU"), "{missing}");
    let failed = refused(NoGpu::Failed("the driver said no".into()));
    assert_eq!(failed, format!("{missing} (the GPU did not open: the driver said no)"));
}

#[test]
fn regression_a_draft_over_the_buffer_limit_is_not_advised_an_auto_engine() {
    // regression: under `auto` too the advice was an engine created with 'cpu' or 'auto'.
    let Some((gpu, facts)) = gpu() else { return };
    // The target's packed matrices fit; the draft's largest, 128 x 256 f32, is a byte over.
    let limit = 128.0 * 256.0 * 4.0 - 1.0;
    let facts = AdapterInfo { max_buffer_bytes: limit, max_binding_bytes: limit, ..facts };
    let (target, draft) = (toy::gguf_of("qwen3", TYPE_Q8_0), toy::gguf());
    for choice in [BackendChoice::Auto, BackendChoice::Webgpu] {
        let mut on_gpu = engine(choice, (gpu.clone(), facts.clone()));
        let options = json!({ "draftModel": { "totalBytes": 1 } });
        let info = load(&mut on_gpu, &PROFILE, &[&target, &draft], options).0.unwrap().to_json();
        assert_eq!(info["backend"], "webgpu");
        let why = info["draftModel"]["refused"].as_str().unwrap();
        assert!(why.starts_with("gpu_buffer_limit: ") && why.contains("backend 'cpu'"), "{why}");
        assert!(!why.contains("'auto'"), "{why}");
    }
}

#[test]
fn a_draft_runs_beside_its_target() {
    let Some(gpu) = gpu() else { return };
    let (gpu_file, cpu_file) = (toy::gguf(), toy::gguf_of("qwen3", TYPE_Q4_0));
    let options = json!({ "draftModel": { "totalBytes": 1 } });
    let mut auto = engine(BackendChoice::Auto, gpu);
    for (target, draft, backend, drafted) in [
        (&cpu_file, &cpu_file, "cpu", true),
        // The GPU could take this draft, but its target is on the CPU.
        (&cpu_file, &gpu_file, "cpu", true),
        (&gpu_file, &gpu_file, "webgpu", true),
        (&gpu_file, &cpu_file, "webgpu", false),
    ] {
        let info = load(&mut auto, &PROFILE, &[target, draft], options.clone()).0.unwrap().to_json();
        assert_eq!((&info["backend"], &info["draftModel"]["loaded"]), (&json!(backend), &json!(drafted)), "{info}");
        if drafted {
            let loaded = auto.begin_chat().unwrap();
            assert_eq!(loaded.draft.as_ref().unwrap().model.backend(), backend);
            auto.finish_chat(loaded, Ok(String::new())).unwrap();
        } else {
            let why = info["draftModel"]["refused"].as_str().unwrap();
            assert!(why.starts_with("unsupported_type: "), "{why}");
        }
    }
}

#[test]
fn an_adapter_follows_its_base_to_the_cpu_and_a_wrong_one_is_refused() {
    let Some((gpu, facts)) = gpu() else { return };
    let (fits, options) = adapter(128);
    let packed = toy::gguf_of("qwen3", TYPE_Q4_0);
    let mut auto = engine(BackendChoice::Auto, (gpu.clone(), facts.clone()));
    let info = load(&mut auto, &PROFILE, &[&fits, &packed], options.clone()).0.unwrap().to_json();
    assert_eq!((&info["backend"], &info["fallback"]["code"]), (&json!("cpu"), &json!("unsupported_type")));
    assert_eq!(info["loraAdapter"]["targets"], 1);

    let (wrong, options_of_wrong) = adapter(64);
    let refused = load(&mut auto, &PROFILE, &[&wrong, &packed], options_of_wrong).0.unwrap_err().to_string();
    assert!(refused.starts_with("adapter_refused: ") && !refused.contains("the GPU"), "one reason, once: {refused}");

    // A device whose largest buffer is under the merged target's 32 KiB.
    let tight = AdapterInfo { max_buffer_bytes: 1024.0, max_binding_bytes: 1024.0, ..facts };
    let base = toy::gguf();
    let mut explicit = engine(BackendChoice::Webgpu, (gpu.clone(), tight.clone()));
    let refused = load(&mut explicit, &PROFILE, &[&fits, &base], options.clone()).0.unwrap_err().to_string();
    assert!(refused.starts_with("adapter_refused: "), "{refused}");
    let mut auto = engine(BackendChoice::Auto, (gpu, tight));
    let info = load(&mut auto, &PROFILE, &[&fits, &base], options).0.unwrap().to_json();
    assert_eq!((&info["backend"], &info["fallback"]["code"]), (&json!("cpu"), &json!("adapter_refused")));
}
