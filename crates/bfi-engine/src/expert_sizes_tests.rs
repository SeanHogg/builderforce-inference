//! `expert_sizes`: what a host is told of a file before a load is what the load goes by.

use bfi_gguf::le_bytes_of;
use bfi_gguf::writer::write_gguf;
use bfi_models::{sequence_shape, streamed_architectures, weight_memory, StreamBackend};

use super::family::as_family;
use super::*;
use crate::expert_sizes;

/// The host of `loaded`, which has the same K/V budget.
const HOST: HostProfile = HostProfile { cpu_kv_budget_bytes: 1 << 20, cpu_memory_cap: u64::MAX };

fn asked(path: &str, options: &Value) -> Result<Option<Value>, EngineError> {
    expert_sizes(path, &LoadOptions::from_json(Some(options)), &HOST)
}

fn told(file: &OnDisk) -> Option<Value> {
    asked(file.path.to_str().unwrap(), &json!({})).unwrap()
}

/// The toy with heads of 32 values, which a `q8_0` cache packs: it keeps the 16 of [`moe`] as F32.
fn wide_moe() -> Vec<u8> {
    let (metadata, mut tensors) = as_family("qwen3moe", &[("attention.key_length", 32)]);
    for tensor in &mut tensors {
        tensor.dims = match tensor.name.as_str() {
            "blk.0.attn_q.weight" => vec![32, 64],
            "blk.0.attn_k.weight" | "blk.0.attn_v.weight" => vec![32, 32],
            "blk.0.attn_output.weight" => vec![64, 32],
            "blk.0.attn_q_norm.weight" | "blk.0.attn_k_norm.weight" => vec![32],
            _ => continue,
        };
        tensor.data = le_bytes_of(&vec![1.0f32; tensor.dims.iter().product::<u64>() as usize]);
    }
    write_gguf(&metadata, &tensors).unwrap()
}

#[test]
fn regression_the_context_and_the_step_told_are_those_of_the_load_with_the_same_options() {
    // regression: a host was not told the context, and got the step of an F32 cache for a load
    // with `q8_0`.
    let bytes = wide_moe();
    let file = OnDisk::new(&bytes);
    let header = ModelHeader::from_bytes(&bytes).unwrap();
    let shape = sequence_shape(&header).unwrap();
    let figures = |options: Value| {
        let told = asked(file.path.to_str().unwrap(), &options).unwrap().expect("a model with experts");
        let [ctx, step] = ["contextTokens", "stepBytes"].map(|key| told[key].as_u64().unwrap());
        let loaded = loaded(&bytes, u64::MAX, &options).unwrap();
        assert_eq!(ctx, loaded.info().context_tokens as u64, "{options}");
        let kv = LoadOptions::from_json(Some(&options)).cpu_kv_dtype();
        let without = shape.cpu_memory_bytes(weight_memory(&header).unwrap(), ctx as usize, kv);
        assert_eq!(without + step, loaded.takes, "{options}");
        (ctx, step)
    };
    let default = figures(json!({}));
    let unpacked = figures(json!({ "kvDtype": "f32" }));
    let packed = figures(json!({ "kvDtype": "q8_0" }));
    // 1 MiB at 256 and at 68 bytes a token, in steps of 256 tokens; the model allows 32,768.
    assert_eq!((unpacked.0, packed.0), (4096, 15_360));
    assert!(packed.1 > unpacked.1, "a packed cache is read through an F32 copy");
    assert_eq!(figures(json!({ "kvDtype": "q8_0", "kvBudgetBytes": 1 << 18 })).0, 3840);
    assert_eq!(figures(json!({ "kvDtype": "bf16" })), default, "a load ignores a type it does not know");
}

#[test]
fn regression_options_that_the_load_refuses_are_refused_in_its_words() {
    let (bytes, ..) = moe();
    let file = OnDisk::new(&bytes);
    let options = file.and(json!({ "expertMemory": "lots" }));
    let e = asked(file.path.to_str().unwrap(), &options).unwrap_err().to_string();
    assert!(e.starts_with("load_failed: "), "{e}");
    assert_eq!(e, refusal(loaded(&bytes, u64::MAX, &options)).to_string());
}

#[test]
fn a_file_says_what_its_load_goes_by() {
    let (bytes, sizes, takes) = moe();
    let told = told(&OnDisk::new(&bytes)).expect("a model with experts");
    let step = told["stepBytes"].as_u64().unwrap();
    let want = json!({
        "architecture": "qwen3moe",
        "totalBytes": sizes.total_bytes,
        "memoryBytes": sizes.memory_bytes,
        "tokenBytes": sizes.token_bytes,
        "minBudgetBytes": sizes.min_budget,
        "stepBytes": step,
        "contextTokens": loaded(&bytes, u64::MAX, &json!({})).unwrap().info().context_tokens,
    });
    assert_eq!(told, want);

    // The rest of what the load takes is what a host knows without this.
    let header = ModelHeader::from_bytes(&bytes).unwrap();
    let kv = LoadOptions::default().cpu_kv_dtype();
    let shape = sequence_shape(&header).unwrap();
    let without = shape.cpu_memory_bytes(weight_memory(&header).unwrap(), shape.cpu_served_context(HOST.cpu_kv_budget_bytes, kv), kv);
    assert!(step > 0);
    assert_eq!(without + step, takes);
}

#[test]
fn a_model_in_two_files_is_sized_by_the_path_of_its_first() {
    let (bytes, ..) = moe();
    let (split, _) = in_two_files(&bytes);
    assert_eq!(told(&split), told(&OnDisk::new(&bytes)));
}

#[test]
fn the_sizes_of_a_family_the_load_refuses_name_it() {
    let keys = [("expert_shared_count", 0), ("attention.kv_lora_rank", 8), ("rope.dimension_count", 8)];
    let (metadata, tensors) = as_family("deepseek2", &keys);
    let bytes = write_gguf(&metadata, &tensors).unwrap();
    let file = OnDisk::new(&bytes);
    assert_eq!(told(&file).expect("a model with experts")["architecture"], "deepseek2");
    let e = refusal(loaded(&bytes, u64::MAX, &file.and(json!({})))).to_string();
    assert!(e.contains("architecture 'deepseek2' is not supported"), "{e}");
    assert!(!streamed_architectures(StreamBackend::Cpu).contains(&"deepseek2"), "what `support()` lists");
}

#[test]
fn a_model_without_experts_has_no_sizes() {
    assert_eq!(told(&OnDisk::new(&toy::gguf())), None);
}

#[test]
fn a_file_that_cannot_be_read_is_an_error_that_names_it() {
    let e = asked("no such file.gguf", &json!({})).unwrap_err().to_string();
    assert!(e.starts_with("load_failed: ") && e.contains("(modelPath no such file.gguf)"), "{e}");
    let e = asked(OnDisk::new(b"not a model").path.to_str().unwrap(), &json!({})).unwrap_err();
    assert_eq!(e.kind, Kind::LoadFailed, "{e}");
}
