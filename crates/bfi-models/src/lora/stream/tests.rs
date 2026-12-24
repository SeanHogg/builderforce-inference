//! The GPU path's CPU-side merge: no device needed — what it hands the resident upload
//! is compared with what the CPU loader places.

use std::sync::Arc;

use bfi_core::CpuBackend;
use bfi_gguf::{f32_to_f16, GgufFile, StreamedTensor, TYPE_F16, TYPE_F32, TYPE_Q1_0, TYPE_Q8_0};

use super::*;
use crate::lora::{write_f32_tensors, LoraConfig};
use crate::test_fixtures::{bonsai_toy, pattern};
use crate::weights::adapted_weight;

/// The toy base's layer-0 `q_proj` (128x128) with a trained rank-2 adapter.
fn toy_and_adapter() -> (GgufFile, Arc<LoraAdapter>) {
    let file = GgufFile::from_bytes("toy.gguf", bonsai_toy(false)).unwrap();
    let bytes = write_f32_tensors(&[
        ("model.layers.0.self_attn.q_proj.lora_A.weight", vec![2, 128], pattern(256, 3)),
        ("model.layers.0.self_attn.q_proj.lora_B.weight", vec![128, 2], pattern(256, 4)),
    ]);
    let config = LoraConfig { r: 2, alpha: 16.0, rslora: false, target_modules: None, base_model: None };
    (file, Arc::new(LoraAdapter::from_parts(config, &bytes).unwrap()))
}

fn streamed(file: &GgufFile, name: &str) -> StreamedTensor {
    let info = file.header().tensor(name).unwrap().clone();
    StreamedTensor { bytes: file.tensor_bytes(name).unwrap().to_vec(), info }
}

/// What the CPU loader places for `name` with the adapter, as f32 values.
fn cpu_merged(file: &GgufFile, name: &str, adapter: &LoraAdapter) -> Vec<f32> {
    let info = file.header().tensor(name).unwrap();
    let t = adapted_weight(&CpuBackend, name, info.ggml_type, &info.dims, file.tensor_bytes(name).unwrap(), Some(adapter)).unwrap();
    t.as_f32().expect("a merged target is f32 on the CPU").to_vec()
}

#[test]
fn the_gpu_merge_hands_the_upload_the_cpu_loaders_merged_tensor() {
    let (file, adapter) = toy_and_adapter();
    let target = "blk.0.attn_q.weight";
    let want = cpu_merged(&file, target, &adapter);

    let mut merge = StreamMerge::new(Arc::clone(&adapter), file.header()).unwrap();
    let f32_upload = merge.clone().resident(streamed(&file, target), MergedType::F32).unwrap();
    assert_eq!(f32_upload.info.ggml_type, TYPE_F32);
    assert_eq!(f32_upload.info.dims, file.header().tensor(target).unwrap().dims, "same shape");
    assert_eq!(f32_upload.bytes, bfi_gguf::le_bytes_of(&want), "bit-identical to the CPU loader's tensor");

    let f16_upload = merge.resident(streamed(&file, target), MergedType::F16).unwrap();
    assert_eq!(f16_upload.info.ggml_type, TYPE_F16);
    let want_f16: Vec<u8> = want.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect();
    assert_eq!(f16_upload.bytes, want_f16, "the CPU merge, rounded to f16");
    merge.finish().unwrap();
}

#[test]
fn for_base_checks_an_adapter_and_is_none_without_one() {
    let (file, adapter) = toy_and_adapter();
    assert!(StreamMerge::for_base(None, file.header()).unwrap().is_none());
    let merge = StreamMerge::for_base(Some(Arc::clone(&adapter)), file.header()).unwrap().expect("a merge");
    assert_eq!(merge.adapter(), adapter.as_ref());
    let wrong = Arc::new(adapter.as_ref().clone().with_architecture("llama"));
    assert!(matches!(StreamMerge::for_base(Some(wrong), file.header()), Err(LoraError::ArchitectureMismatch { .. })));
}

#[test]
fn tensors_the_adapter_does_not_change_pass_through_packed() {
    let (file, adapter) = toy_and_adapter();
    let mut merge = StreamMerge::new(adapter, file.header()).unwrap();
    for info in &file.header().tensors {
        if info.name == "blk.0.attn_q.weight" {
            continue;
        }
        let t = streamed(&file, &info.name);
        let out = merge.resident(streamed(&file, &info.name), MergedType::F16).unwrap();
        assert_eq!((out.info.ggml_type, &out.bytes), (t.info.ggml_type, &t.bytes), "{}", info.name);
    }
    assert!(matches!(merge.finish(), Err(LoraError::MissingTensor { tensor, .. }) if tensor == "blk.0.attn_q.weight"));
}

#[test]
fn regression_a_zero_adapter_uploads_the_target_packed() {
    let file = GgufFile::from_bytes("toy.gguf", bonsai_toy(false)).unwrap();
    let bytes = write_f32_tensors(&[
        ("model.layers.0.self_attn.q_proj.lora_A.weight", vec![2, 128], pattern(256, 3)),
        ("model.layers.0.self_attn.q_proj.lora_B.weight", vec![128, 2], vec![0.0; 256]),
    ]);
    let config = LoraConfig { r: 2, alpha: 16.0, rslora: false, target_modules: None, base_model: None };
    let adapter = Arc::new(LoraAdapter::from_parts(config, &bytes).unwrap());
    let mut merge = StreamMerge::new(Arc::clone(&adapter), file.header()).unwrap();
    let t = streamed(&file, "blk.0.attn_q.weight");
    let out = merge.resident(streamed(&file, "blk.0.attn_q.weight"), MergedType::F16).unwrap();
    assert_eq!((out.info.ggml_type, out.bytes), (t.info.ggml_type, t.bytes));
    assert_eq!(adapter.largest_merged(2), None, "nothing is merged");
    merge.finish().unwrap();
}

#[test]
fn the_merged_type_follows_the_resident_weight_types_and_sizes_the_growth() {
    assert_eq!(MergedType::for_resident(&[TYPE_Q1_0, TYPE_Q8_0, TYPE_F16, TYPE_F32]), MergedType::F16);
    assert_eq!(MergedType::for_resident(&[TYPE_Q8_0, TYPE_F32]), MergedType::F32);
    assert_eq!(MergedType::F16.encode(&[1.0, -2.0]), [f32_to_f16(1.0).to_le_bytes(), f32_to_f16(-2.0).to_le_bytes()].concat());
    assert_eq!(MergedType::F32.encode(&[1.5]), 1.5f32.to_le_bytes().to_vec());

    let (file, adapter) = toy_and_adapter();
    let header = file.header();
    assert_eq!(adapter.largest_merged(2), Some(("blk.0.attn_q.weight", 128 * 128 * 2)));
    assert_eq!(adapter.largest_merged(4), Some(("blk.0.attn_q.weight", 128 * 128 * 4)));
    assert_eq!(adapter.extra_bytes(header), adapter.extra_bytes_as(header, 4));
    assert!(adapter.extra_bytes_as(header, 2) < adapter.extra_bytes_as(header, 4), "f16 halves the growth");
}
