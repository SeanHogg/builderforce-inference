//! A bias in a dense model's file (qwen3 or a family) is a refusal of its header, given
//! before an adapter is looked at.

use super::*;
use crate::lora::{write_f32_tensors, LoraAdapter, LoraConfig, LoraError};

use super::family_tests::{family_toys, toy_meta};

/// An adapter on the `q_proj` of layer 9, which the two-layer toys do not have.
fn adapter_missing_its_target() -> LoraAdapter {
    let config = LoraConfig { r: 1, alpha: 1.0, rslora: false, target_modules: None, base_model: None };
    let bytes = write_f32_tensors(&[
        ("model.layers.9.self_attn.q_proj.lora_A.weight", vec![1, 8], vec![1.0; 8]),
        ("model.layers.9.self_attn.q_proj.lora_B.weight", vec![8, 1], vec![1.0; 8]),
    ]);
    LoraAdapter::from_parts(config, &bytes).unwrap()
}

#[test]
fn regression_a_bias_is_reported_before_an_invalid_adapter() {
    // regression: the loads with an adapter and `check_header` parsed the header without
    // the bias check, so they gave the adapter's error or accepted the file.
    let adapter = adapter_missing_its_target();
    // The llama toy's tensors carry Q/K norms: under a qwen3 header they are a whole qwen3.
    let [(_, qwen3), ..] = family_toys();
    for (arch, mut tensors) in family_toys().into_iter().chain([("qwen3", qwen3)]) {
        let load = |tensors: &[bfi_gguf::writer::TensorWrite]| {
            let (_d, file) = open_bytes(&write_gguf(&toy_meta(arch, 2), tensors).unwrap());
            let header = file.header();
            let from_file = load_model_with(&file, Arc::new(CpuBackend), Some(&adapter)).err();
            let streamed = StreamLoader::new_adapted(Arc::new(CpuBackend), header, Some(Arc::new(adapter.clone()))).err();
            (check_header(header).err(), [from_file.expect("file load"), streamed.expect("streamed load")])
        };

        // Without a bias the adapter is what is refused.
        let (checked, loads) = load(&tensors);
        assert!(checked.is_none(), "{arch}: {checked:?}");
        for e in loads {
            assert!(matches!(LoraError::in_chain(&e), Some(LoraError::MissingTensor { .. })), "{arch}: {e:#}");
        }

        tensors.push(ones_write("blk.0.attn_q.bias", vec![8]));
        let (checked, loads) = load(&tensors);
        for e in loads.into_iter().chain([checked.expect("check_header accepted a bias")]) {
            assert!(LoraError::in_chain(&e).is_none(), "{arch}: {e:#}");
            assert!(format!("{e:#}").contains("blk.0.attn_q.bias"), "{arch}: {e:#}");
        }
    }
}
