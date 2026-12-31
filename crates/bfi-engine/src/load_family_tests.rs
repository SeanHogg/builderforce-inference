//! The toy with experts as a file of another family, and what the engine answers with one.

use std::collections::BTreeMap;

use bfi_gguf::writer::write_gguf;
use bfi_gguf::{le_bytes_of, MetaValue, TYPE_F32};

use super::*;

/// The toy's header as one of family `arch`, with `keys` too, and its tensors.
pub(super) fn as_family(arch: &str, keys: &[(&str, u32)]) -> (BTreeMap<String, MetaValue>, Vec<TensorWrite>) {
    let (whole, tensors) = taken_apart(&moe_gguf());
    let own = |key: &str| key.replace("qwen3moe.", &format!("{arch}."));
    let mut metadata: BTreeMap<_, _> = whole.header().metadata.iter().map(|(key, value)| (own(key), value.clone())).collect();
    metadata.insert("general.architecture".into(), MetaValue::String(arch.into()));
    metadata.extend(keys.iter().map(|(key, value)| (format!("{arch}.{key}"), MetaValue::U32(*value))));
    (metadata, tensors)
}

/// A `glm4moe` file: half a head is rotated, Q has a bias, the router has one too, one expert is
/// shared, and an MTP block follows that is not run. Matrices differ from row to row, so that the
/// answer follows the prompt and the experts chosen.
pub(super) fn glm() -> Vec<u8> {
    let keys = [("block_count", 2), ("nextn_predict_layers", 1), ("expert_shared_count", 1), ("rope.dimension_count", 8)];
    let (metadata, mut tensors) = as_family("glm4moe", &keys);
    let norm = tensors.iter_mut().find(|t| t.name == "blk.0.ffn_norm.weight").unwrap();
    norm.name = "blk.0.post_attention_norm.weight".into();
    let added: [(&str, &[u64]); 6] = [
        ("blk.0.attn_q.bias", &[32]),
        ("blk.0.exp_probs_b.bias", &[4]),
        ("blk.0.ffn_gate_shexp.weight", &[32, 32]),
        ("blk.0.ffn_up_shexp.weight", &[32, 32]),
        ("blk.0.ffn_down_shexp.weight", &[32, 32]),
        ("blk.1.nextn.eh_proj.weight", &[64, 32]),
    ];
    tensors.extend(added.map(|(name, dims)| {
        let ones = vec![1.0f32; dims.iter().product::<u64>() as usize];
        TensorWrite { name: name.into(), dims: dims.to_vec(), ty: lookup_type(TYPE_F32).unwrap(), data: le_bytes_of(&ones) }
    }));
    for (seed, tensor) in tensors.iter_mut().enumerate().filter(|(_, t)| t.dims.len() > 1) {
        // 61 divides no row, so no two are alike.
        let values = (0..tensor.data.len() / 4).map(|i| ((i * 37 + seed * 11) % 61) as f32 / 61.0 - 0.5);
        tensor.data = le_bytes_of(&values.collect::<Vec<f32>>());
    }
    write_gguf(&metadata, &tensors).unwrap()
}

/// The `n` most likely tokens after `prompt`, one after another, and the logits after the last.
fn greedy(loaded: &mut Loaded, prompt: &str, n: usize) -> (Vec<u32>, Vec<f32>) {
    let ids = loaded.tokenizer.encode(prompt, true).unwrap();
    let mut logits = forward(loaded, &ids);
    let mut answer = Vec::new();
    for _ in 0..n {
        // The first of equals, as the sampler takes it.
        let best = (1..logits.len()).fold(0, |best, i| if logits[i] > logits[best] { i } else { best });
        answer.push(best as u32);
        logits = forward(loaded, &[best as u32]);
    }
    (answer, logits)
}

#[test]
fn a_glm4moe_file_answers_as_in_the_native_engine_whole_and_paged() {
    let bytes = glm();
    let file = OnDisk::new(&bytes);
    let mut streamed = loaded(&bytes, u64::MAX, &json!({})).unwrap();
    let takes = streamed.takes;
    let mut whole = loaded(&bytes, takes, &file.and(json!({}))).unwrap();
    let mut paged = loaded(&bytes, takes - 1, &file.and(json!({}))).unwrap();
    assert!(whole.paged().is_none() && paged.paged().is_some());

    let native = bfi_runtime::Engine::load(&file.path).unwrap().generate_greedy_trace("abc", 8).unwrap().token_ids;
    assert_eq!(native.len(), 8);
    let (_, want) = greedy(&mut streamed, "abc", 8);
    assert!(want.iter().all(|v| v.is_finite()), "{want:?}");
    for (what, loaded) in [("streamed", &mut streamed), ("whole", &mut whole), ("paged", &mut paged)] {
        assert_eq!(loaded.info().arch, "glm4moe", "{what}");
        loaded.model.rewind(0);
        assert_eq!(greedy(loaded, "abc", 8), (native.clone(), want.clone()), "{what}");
    }
    assert!(paged.paged().unwrap().now().bytes_read > 0);
}
