//! `support()`'s record, and the loader check its `architectures` come from.

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, MetaValue, TYPE_F32};

use super::*;
use crate::errors::EngineError;
use crate::host::HostProfile;
use crate::load_options::LoadOptions;
use crate::stream::ByteSource;
use crate::test_support::block_on;

fn support(webgpu: AdapterInfo) -> Value {
    let cpu = CpuInfo { simd: true, threads: 4, kv_budget_bytes: 1, max_memory_bytes: 2, device_memory_bytes: None };
    Support { webgpu, cpu }.to_json()
}

#[test]
fn regression_support_lists_the_architectures_of_each_backend() {
    // regression: a host had to keep its own list of the model families it may download.
    let gpu = AdapterInfo { supported: true, reason: None, max_buffer_bytes: 8.0, max_binding_bytes: 4.0, f16: true };
    let backends = &support(gpu)["backends"];
    #[cfg(not(target_family = "wasm"))]
    let weights = ["F32", "F16", "Q5_0", "Q8_0", "Q4_K", "Q6_K", "Q1_0"];
    #[cfg(target_family = "wasm")]
    let weights = ["F32", "F16", "Q5_0", "Q8_0", "Q1_0"];
    assert_eq!(
        backends["webgpu"],
        json!({
            "supported": true, "maxBufferBytes": 8.0, "maxStorageBufferBindingSizeBytes": 4.0, "f16": true,
            "architectures": ["qwen3"], "weightTypes": weights,
        })
    );
    assert_eq!(
        backends["cpu"],
        json!({
            "supported": true, "simd": true, "threads": 4, "kvBudgetBytes": 1, "maxMemoryBytes": 2,
            "architectures": ["qwen3", "mamba", "llama", "gemma3", "phi3", "qwen35", "qwen3moe", "glm4moe"],
            "weightTypes": ["F32", "F16", "Q4_0", "Q5_0", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "BF16", "PQ2_0", "PTQ1_0", "Q1_0"],
        })
    );
    let none = support(AdapterInfo::unsupported("no adapter"));
    assert_eq!(none["backends"]["webgpu"]["architectures"], json!([]));
    assert_eq!(none["backends"]["webgpu"]["weightTypes"], json!([]));
    assert_eq!(none["backends"]["cpu"]["architectures"], json!(["qwen3", "mamba", "llama", "gemma3", "phi3", "qwen35", "qwen3moe", "glm4moe"]));
}

/// A GGUF in small chunks, counting the bytes a load took.
struct Chunks {
    file: Vec<u8>,
    at: usize,
}

impl ByteSource for Chunks {
    async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let end = (self.at + 256).min(self.file.len());
        let chunk = self.file[self.at..end].to_vec();
        self.at = end;
        Ok((!chunk.is_empty()).then_some(chunk))
    }
}

/// The CPU load's error for a header that names only `arch`, and the bytes it read of a
/// file with 1 MiB of weights.
fn load_error(arch: &str) -> (String, usize) {
    let meta = BTreeMap::from([("general.architecture".to_string(), MetaValue::String(arch.into()))]);
    let weights = TensorWrite {
        name: "token_embd.weight".into(),
        dims: vec![1 << 18],
        ty: lookup_type(TYPE_F32).unwrap(),
        data: vec![0; 1 << 20],
    };
    let mut source = Chunks { file: write_gguf(&meta, &[weights]).unwrap(), at: 0 };
    let total = source.file.len() as f64;
    let mut progress = |_, _| ();
    let load = crate::load_host::load(&HostProfile::WASM, &mut source, total, &mut progress, LoadOptions::default(), None);
    let error = block_on(load).err().expect("a header without its sizes never loads").to_string();
    (error, source.at)
}

#[test]
fn regression_a_load_accepts_the_listed_architectures_and_refuses_others_at_the_header() {
    // regression: the refusal named the "browser engine" in every host.
    for arch in streamed_architectures(StreamBackend::Cpu) {
        let (error, _) = load_error(arch);
        assert!(error.contains(&format!("missing GGUF metadata {arch}.")), "{arch} passes the check: {error}");
    }
    for arch in ["deepseek2", "nosuch"] {
        let (error, read) = load_error(arch);
        let only = streamed_architectures(StreamBackend::Cpu).join(", ");
        assert_eq!(error, format!("load_failed: architecture '{arch}' is not supported by the CPU engine ({only} only)"));
        assert!(read <= 1024, "{arch}: refused after {read} bytes, with weights read");
    }
}

#[path = "../../bfi-models/src/mamba/fixture.rs"]
mod mamba_fixture;

#[test]
fn regression_mamba_load_refuses_a_budget_below_fixed_state() {
    let (meta, tensors) = mamba_fixture::parts(false);
    let mut source = Chunks { file: write_gguf(&meta, &tensors).unwrap(), at: 0 };
    let total = source.file.len() as f64;
    let opts = LoadOptions { kv_budget_bytes: Some(127), ..Default::default() };
    let mut progress = |_, _| ();
    let load = crate::load_host::load(&HostProfile::WASM, &mut source, total, &mut progress, opts, None);
    let error = block_on(load).err().expect("a fixed state cannot shrink").to_string();
    assert!(error.contains("cpu_memory_exceeded: 128 bytes of recurrent state exceed kvBudgetBytes (127)"), "{error}");
}
