//! The streaming CPU load (`BfiEngine` without a GPU) against the file load the
//! native `bfi` runs: same backend, same `assemble`, so the logits must be IDENTICAL.

use std::sync::Arc;

use bfi_core::{Backend, CpuBackend, DType};
use bfi_gguf::{GgufFile, TensorStream};

use super::*;
use crate::kv_plan::KvShape;
use crate::session::CONTEXT_EXCEEDED;
use crate::test_fixtures::{bonsai_toy, bonsai_toy_yarn, bonsai_toy_yarn_from};
#[cfg(target_pointer_width = "64")]
use crate::kv_rows;
use crate::{load_model, SeqState};

fn cpu() -> Arc<dyn Backend> {
    Arc::new(CpuBackend)
}

/// Stream `bytes` into a loader in `chunk`-byte pieces, as `ReadableStream` chunks arrive.
pub(crate) fn streamed(bytes: &[u8], chunk: usize) -> StreamLoader {
    let mut stream = TensorStream::new();
    let mut loader: Option<StreamLoader> = None;
    let feed = |stream: &TensorStream, loader: &mut Option<StreamLoader>, done: Vec<bfi_gguf::StreamedTensor>| {
        if loader.is_none() {
            if let Some(h) = stream.header() {
                *loader = Some(StreamLoader::new(cpu(), h).unwrap());
            }
        }
        for t in done {
            loader.as_mut().expect("header precedes tensors").accept(t).unwrap();
        }
    };
    for c in bytes.chunks(chunk) {
        let done = stream.push(c).unwrap();
        feed(&stream, &mut loader, done);
    }
    let tail = stream.flush_header().unwrap();
    feed(&stream, &mut loader, tail);
    stream.finish().unwrap();
    loader.unwrap()
}

fn file_logits(bytes: &[u8], prompt: &[u32], step: u32) -> (Vec<f32>, Vec<f32>) {
    let file = GgufFile::from_bytes("toy.gguf", bytes.to_vec()).unwrap();
    let model = load_model(&file, cpu()).unwrap();
    let mut state = SeqState::allocate(&model.state_layout());
    let pos: Vec<i32> = (0..prompt.len() as i32).collect();
    let a = model.forward(prompt, &pos, &mut state).unwrap().values;
    let b = model.forward(&[step], &[prompt.len() as i32], &mut state).unwrap().values;
    (a, b)
}

#[test]
fn regression_streamed_bonsai_reuses_every_packed_matrix_buffer() {
    // Two layers with seven Q1 matrices apiece, token embedding and optional output.
    // Check ownership across the actual stream -> loader -> dyn Backend boundary.
    let layer_blocks = 128 + 64 + 64 + 128 + 3 * 256;
    for (tied, count, tables) in [(true, 15, 1), (false, 16, 2)] {
        let total = (2 * layer_blocks + tables * 16) * bfi_gguf::BLOCK_Q1_0_BYTES;
        let mut stream = TensorStream::new();
        let mut done = stream.push(&bonsai_toy(tied)).unwrap();
        done.extend(stream.flush_header().unwrap());
        let mut loader = StreamLoader::new(cpu(), stream.header().unwrap()).unwrap();
        stream.finish().unwrap();
        let mut reused = (0, 0);
        for t in done {
            let name = t.info.name.clone();
            let (ptr, len, ty) = (t.bytes.as_ptr(), t.bytes.len(), t.info.ggml_type);
            loader.accept(t).unwrap();
            if ty == bfi_gguf::TYPE_Q1_0 {
                let bfi_core::Storage::Quant { bytes, .. } = &loader.tensors[&name].storage else { panic!("{name}") };
                assert_eq!(bytes.as_ptr(), ptr, "{name} was copied");
                assert_eq!(bytes.len(), len);
                reused.0 += 1;
                reused.1 += len;
            }
        }
        assert_eq!(reused, (count, total));
    }
}

#[test]
fn streamed_cpu_load_matches_the_file_load_exactly() {
    for tied in [false, true] {
        let bytes = bonsai_toy(tied);
        let prompt = [1u32, 5, 9, 3, 14];
        let (want_prompt, want_step) = file_logits(&bytes, &prompt, 7);
        for chunk in [7, 4096, bytes.len()] {
            let loader = streamed(&bytes, chunk);
            assert_eq!(
                loader.sequence_shape().kv,
                KvShape { n_layer: 2, n_head_kv: 1, head_dim: 64, values: Default::default(), trained_ctx: 32 }
            );
            let mut s = loader.finish(32, DType::F32).unwrap();
            assert_eq!((s.architecture(), s.n_vocab(), s.n_ctx()), ("qwen3", 16, 32));
            assert!(s.params() > 0);
            assert_eq!(s.forward(&prompt).unwrap(), want_prompt, "tied={tied} chunk={chunk}");
            assert_eq!(s.forward(&[7]).unwrap(), want_step, "tied={tied} chunk={chunk}");
            assert_eq!(s.n_past(), prompt.len() + 1);
        }
    }
}

#[test]
fn the_kv_budget_caps_the_served_context() {
    let bytes = bonsai_toy(true);
    let mut s = streamed(&bytes, 4096).finish(8, DType::F32).unwrap();
    assert_eq!(s.n_ctx(), 8);
    s.forward(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let over = s.forward(&[1]).unwrap_err().to_string();
    assert!(over.starts_with(CONTEXT_EXCEEDED), "{over}");
    // Never above the trained window.
    assert_eq!(streamed(&bytes, 4096).finish(10_000, DType::F32).unwrap().n_ctx(), 32);
}

#[test]
fn rewind_reuses_the_cached_prefix() {
    let bytes = bonsai_toy(false);
    let mut whole = streamed(&bytes, 4096).finish(32, DType::F32).unwrap();
    let want = whole.forward(&[1, 5, 9, 3]).unwrap();

    let mut s = streamed(&bytes, 4096).finish(32, DType::F32).unwrap();
    s.forward(&[1, 5, 2, 2, 2]).unwrap();
    s.rewind(2);
    assert_eq!(s.n_past(), 2);
    assert_eq!(s.forward(&[9, 3]).unwrap(), want);
    // A rewind past the end is a no-op.
    s.rewind(100);
    assert_eq!(s.n_past(), 4);
}

#[test]
fn embed_is_a_unit_vector_of_n_embd_and_ignores_what_was_cached() {
    let bytes = bonsai_toy(true);
    let mut s = streamed(&bytes, 4096).finish(32, DType::F32).unwrap();
    let a = s.embed(&[1, 5, 9]).unwrap();
    let len: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((len - 1.0).abs() < 1e-4, "norm {len}");
    // A chat's cached prefix is never part of the vector: the same input, the same bits.
    s.forward(&[2, 2, 2, 2]).unwrap();
    assert_eq!(s.embed(&[1, 5, 9]).unwrap(), a);
    assert_eq!(s.n_past(), 3);
    // Different input, different vector.
    assert_ne!(s.embed(&[1, 5, 10]).unwrap(), a);
}

#[test]
fn regression_a_streamed_yarn_model_runs_scaled_like_the_file_load() {
    // regression: no qwen3 loader read the scaling keys. The streamed model gives the file
    // load's bits, one token at a time gives the prompt's, and the plain toy gives others.
    let [scaled, _] = bonsai_toy_yarn();
    let prompt = [1u32, 5, 9, 3, 14];
    let of_file = |bytes: Vec<u8>| {
        let model = load_model(&GgufFile::from_bytes("toy.gguf", bytes).unwrap(), cpu()).unwrap();
        let mut state = SeqState::allocate(&model.state_layout());
        model.forward(&prompt, &[0, 1, 2, 3, 4], &mut state).unwrap().as_slice().to_vec()
    };
    let want = of_file(scaled.clone());
    let mut whole = streamed(&scaled, 4096).finish(32, DType::F32).unwrap();
    assert_eq!(whole.forward(&prompt).unwrap().as_slice(), want);
    let mut steps = streamed(&scaled, 4096).finish(32, DType::F32).unwrap();
    let last = prompt.map(|t| steps.forward(&[t]).unwrap().to_vec());
    assert_eq!(last[4], want);
    assert_ne!(of_file(bonsai_toy(true)), want);
}

#[test]
fn regression_a_smaller_cache_does_not_change_a_yarn_models_logits() {
    // regression: the served context is set on the config before the model is built from it.
    // Without an original context in the header YaRN stretches the trained one (32), so a
    // cache of 8 must rotate as one of 32 does, not as a model trained on 8.
    let logits = |original: Option<u32>, n_ctx: usize| {
        let [bytes, _] = bonsai_toy_yarn_from(original);
        let mut s = streamed(&bytes, 4096).finish(n_ctx, DType::F32).unwrap();
        assert_eq!(s.n_ctx(), n_ctx);
        s.forward(&[1, 5, 9, 3, 14]).unwrap()
    };
    let whole = logits(None, 32);
    assert_eq!(logits(None, 8), whole);
    assert_eq!(logits(Some(32), 8), whole);
    assert_ne!(logits(Some(8), 8), whole, "the toy must tell the two apart");
}

#[test]
fn embed_matches_the_model_pass_and_refuses_an_overflowing_input() {
    let bytes = bonsai_toy(true);
    let file = GgufFile::from_bytes("toy.gguf", bytes.clone()).unwrap();
    let model = load_model(&file, cpu()).unwrap();
    let mut state = SeqState::allocate(&model.state_layout());
    let want = crate::embed_ids(model.as_ref(), &[1, 5, 9], &mut state).unwrap();
    assert_eq!(want.len(), model.n_embd());

    let mut s = streamed(&bytes, 4096).finish(32, DType::F32).unwrap();
    assert_eq!(s.embed(&[1, 5, 9]).unwrap(), want);
    assert!(s.embed(&[]).is_err());
    let too_long: Vec<u32> = vec![1; 33];
    assert!(s.embed(&too_long).unwrap_err().to_string().starts_with(CONTEXT_EXCEEDED));
}

#[test]
fn rejects_out_of_vocab_tokens_and_other_architectures() {
    let bytes = bonsai_toy(true);
    let mut s = streamed(&bytes, 4096).finish(32, DType::F32).unwrap();
    assert!(s.forward(&[16]).unwrap_err().to_string().contains("n_vocab"));
    assert!(s.forward(&[]).is_err());

    let mut meta = std::collections::BTreeMap::new();
    meta.insert("general.architecture".into(), bfi_gguf::MetaValue::String("llama".into()));
    let other = bfi_gguf::writer::write_gguf(&meta, &[]).unwrap();
    let mut stream = TensorStream::new();
    stream.push(&other).unwrap();
    stream.flush_header().unwrap();
    let err = StreamLoader::new(cpu(), stream.header().unwrap()).err().unwrap().to_string();
    assert!(err.contains("llama"), "{err}");
}

#[test]
#[cfg(target_pointer_width = "64")]
fn regression_a_load_and_a_prompt_do_not_need_the_memory_of_the_whole_context() {
    // regression: a load was refused for a context that no request had asked for. No header may
    // name one of 2^48 tokens, which no machine has the memory for: `lib_state_tests` has the
    // refusal of a state that long, and `state::room` that of a sequence that grows to it.
    let bytes = bonsai_toy(false);
    // More tokens than a sequence starts with rows for.
    let prompt: Vec<u32> = (0..300).map(|i| i % 16).collect();
    let run = |n_ctx: usize| {
        let mut loader = streamed(&bytes, 4096);
        loader.cfg.attention().unwrap().n_ctx = n_ctx;
        let mut session = loader.finish(usize::MAX, DType::F32).unwrap();
        assert_eq!(session.n_ctx(), n_ctx);
        let first = session.forward(&prompt[..5]).unwrap();
        assert_eq!(session.state().host().unwrap().k[0].shape[0], kv_rows(0, n_ctx), "{n_ctx}");
        let last = session.forward(&prompt[5..]).unwrap();
        assert_eq!(session.state().host().unwrap().k[0].shape[0], kv_rows(300, n_ctx), "{n_ctx}");
        [first, last]
    };
    assert_eq!(run(1 << 48), run(512), "the logits do not depend on the limit");
}
