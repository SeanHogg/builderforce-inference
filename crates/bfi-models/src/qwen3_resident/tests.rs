//! Resident qwen3 vs the CPU reference, on native wgpu (skipped without an adapter).

use super::*;
use std::sync::Arc;

use bfi_core::resident::{block_on, open_native, Gpu, ResidentError};
use bfi_core::{max_rel_err, CpuBackend};
use bfi_gguf::{GgufFile, TensorStream};

use crate::kv_plan::KvShape;
use crate::test_fixtures::{bonsai_toy, bonsai_toy_f32, bonsai_toy_yarn, norm, streamed_whole, toy_q_adapter, toy_streamed_adapters, typed_toy};
use crate::SeqState;

#[test]
fn regression_windows_large_k_prefill_yields_after_at_most_eight_tokens() {
    use bfi_gguf::{TYPE_F16, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

    let threshold = 3_000_000_000;
    let default = PREFILL_CHUNK * PREFILL_YIELD_CHUNKS;
    for ty in [TYPE_Q4_K, TYPE_Q6_K] {
        let limit = |chunk, windows, params| {
            // Mixed models can have unquantized matrices before the first K weight.
            prefill_yield_limit(chunk, windows, params, [TYPE_F16, TYPE_Q8_0, ty].into_iter())
        };
        assert_eq!(limit(PREFILL_CHUNK, true, threshold), 8);
        assert_eq!(limit(PREFILL_CHUNK, true, 4_000_000_000), 8);
        assert_eq!(limit(1, true, threshold), PREFILL_YIELD_CHUNKS);
        assert_eq!(limit(PREFILL_CHUNK, true, threshold - 1), default);
        assert_eq!(limit(PREFILL_CHUNK, false, threshold), default);
    }
    let others = [TYPE_F16, TYPE_Q8_0, TYPE_Q1_0];
    assert_eq!(prefill_yield_limit(PREFILL_CHUNK, true, threshold, others.into_iter()), default);
}

#[test]
fn regression_import_kv_takes_only_export_kv_shaped_layers() {
    // regression: import_kv checked only the dtype and the word count, so an F32 CPU
    // cache ([cap, hkv, d]) or another model's rows were read as this cache's words.
    assert!(is_export_shape(&[5, 64], 5, 64));
    assert!(is_export_shape(&[9, 64], 5, 64), "more rows than imported");
    assert!(!is_export_shape(&[4, 64], 5, 64), "fewer rows");
    assert!(!is_export_shape(&[5, 32], 5, 64), "another row width (f16 vs f32 words)");
    assert!(!is_export_shape(&[5, 1, 64], 5, 64), "a CPU cache [cap, hkv, d]");
    assert!(!is_export_shape(&[320], 5, 64), "flat words");
}

#[test]
fn regression_both_streaming_loaders_accept_and_refuse_the_same_adapters() {
    // regression: Qwen3ResidentLoader::new_adapted and StreamLoader::new_adapted each
    // opened their config and adapter merge inline; both now go through `StreamMerge::new`.
    // Every adapter is still accepted by both or refused by both with the same typed error
    // (a wrong-shape adapter is a ShapeMismatch from either).
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the resident qwen3 tests") else { return };
    let file = GgufFile::from_bytes("toy.gguf", bonsai_toy(false)).unwrap();
    let header = file.header();
    let refusal = |e: anyhow::Error| e.downcast_ref::<crate::lora::LoraError>().cloned().expect("a typed adapter refusal");
    for (case, adapter) in toy_streamed_adapters() {
        let adapter = Arc::new(adapter);
        let resident = Qwen3ResidentLoader::new_adapted(gpu.clone(), header, Some(Arc::clone(&adapter))).err().map(refusal);
        let stream = crate::StreamLoader::new_adapted(Arc::new(CpuBackend), header, Some(Arc::clone(&adapter))).err().map(refusal);
        assert_eq!(resident, stream, "{case}");
        assert_eq!(resident, adapter.check_base(header).err(), "{case}");
    }
    let wrong = Some(Arc::new(toy_q_adapter(64)));
    let err = Qwen3ResidentLoader::new_adapted(gpu, header, wrong).err().map(refusal);
    assert!(matches!(err, Some(crate::lora::LoraError::ShapeMismatch { .. })));
}

#[test]
fn regression_the_gpu_takes_exactly_the_types_it_lists() {
    // regression: a host had to keep its own list of the types each backend takes.
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the resident qwen3 tests") else { return };
    let listed = crate::streamed_weight_types(crate::StreamBackend::WebGpu);
    assert!(listed.contains(&"Q1_0"), "{listed:?}");
    for ty in bfi_gguf::TYPES {
        let (stream, tensors) = streamed_whole(&typed_toy(ty));
        let mut loader = Qwen3ResidentLoader::new(gpu.clone(), stream.header().unwrap()).unwrap();
        let placed: Result<Vec<()>> = tensors.into_iter().map(|t| loader.accept(t)).collect();
        assert_eq!(placed.is_ok(), listed.contains(&ty.name), "{}: {:?}", ty.name, placed.as_ref().err());
        let Err(e) = placed else { continue };
        assert!(matches!(e.downcast_ref(), Some(ResidentError::UnsupportedType { .. })), "{}: {e:#}", ty.name);
    }
}

#[test]
fn regression_a_matrix_over_the_devices_buffer_limit_is_refused_at_the_header_by_name() {
    // regression: only a merged adapter target was compared with the limit, so a file with a
    // larger matrix was refused by its upload, too late for another backend to take it.
    let file = GgufFile::from_bytes("toy.gguf", bonsai_toy(false)).unwrap();
    let header = file.header();
    let bytes = |t: &bfi_gguf::TensorInfo| bfi_gguf::lookup_type(t.ggml_type).unwrap().bytes_for_elems(t.n_elems()).unwrap();
    let matrices = header.tensors.iter().filter(|t| t.dims.len() > 1);
    let largest = matrices.map(|t| bytes(t).next_multiple_of(4)).max().unwrap();
    Qwen3ResidentLoader::check_buffers(header, None, largest).unwrap();
    match Qwen3ResidentLoader::check_buffers(header, None, largest - 1) {
        Err(ResidentError::BufferLimit { tensor, bytes: needs, limit }) => {
            assert_eq!((needs, limit), (largest, largest - 1));
            assert_eq!(bytes(header.tensor(&tensor).unwrap()).next_multiple_of(4), largest, "{tensor}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_type_that_is_uploaded_as_another_is_checked_as_that_one_at_the_header() {
    let file = GgufFile::from_bytes("toy.gguf", typed_toy(bfi_gguf::lookup_type(bfi_gguf::TYPE_Q5_0).unwrap())).unwrap();
    Qwen3ResidentLoader::check(file.header(), None).unwrap();
    // The largest matrix is 256 by 256, in blocks of 32 that take 34 bytes as Q8_0.
    let largest = 256 * 256 / 32 * 34;
    Qwen3ResidentLoader::check_buffers(file.header(), None, largest).unwrap();
    assert!(matches!(
        Qwen3ResidentLoader::check_buffers(file.header(), None, largest - 1),
        Err(ResidentError::BufferLimit { bytes, .. }) if bytes == largest
    ));
}

#[test]
fn a_family_the_gpu_does_not_list_is_refused_at_the_header_by_name() {
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the resident qwen3 tests") else { return };
    let listed = crate::streamed_architectures(crate::StreamBackend::WebGpu);
    assert_eq!(listed, ["qwen3"]);
    for arch in ["llama", "gemma3", "qwen35", "unknown"] {
        let meta = [("general.architecture".to_string(), bfi_gguf::MetaValue::String(arch.into()))].into();
        let bytes = bfi_gguf::writer::write_gguf(&meta, &[norm("output_norm.weight", 8, 1)]).unwrap();
        let file = GgufFile::from_bytes("other.gguf", bytes).unwrap();
        let opened = Qwen3ResidentLoader::new(gpu.clone(), file.header()).map(drop);
        for refused in [opened, Qwen3ResidentLoader::check(file.header(), None)] {
            let e = refused.expect_err(arch).to_string();
            assert!(e.contains(arch) && e.contains("qwen3"), "{e}");
        }
    }
}

#[test]
fn context_budget_is_bounded_by_kv_binding_and_training() {
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the resident qwen3 tests") else { return };
    let bytes = bonsai_toy(false);
    let mut stream = TensorStream::new();
    stream.push(&bytes).unwrap();
    stream.flush_header().unwrap();
    let loader = Qwen3ResidentLoader::new(gpu, stream.header().unwrap()).unwrap();
    // toy: 2 layers, 1 kv head × 64; trained ctx 32.
    let shape = loader.kv_shape();
    assert_eq!(shape, KvShape { n_layer: 2, n_head_kv: 1, head_dim: 64, values: Default::default(), trained_ctx: 32 });
    assert_eq!(crate::kv_plan::kv_bytes_per_token(&shape, false), 2 * 2 * 64 * 4);
    assert_eq!(crate::served_context(&shape, false, u64::MAX, u64::MAX), 32);
    assert_eq!(crate::served_context(&shape, false, 10 * 1024, u64::MAX), 10);
    assert_eq!(crate::served_context(&shape, true, 10 * 1024, u64::MAX), 20);
}

#[test]
fn resident_matches_cpu_qwen3_prompt_then_decode_f32_kv() {
    resident_vs_cpu(false, 2e-3, u64::MAX);
}

#[test]
fn resident_matches_cpu_qwen3_prompt_then_decode_f16_kv() {
    resident_vs_cpu(true, 1e-2, u64::MAX);
}

#[test]
fn small_binding_shrinks_prefill_chunk_not_results() {
    // 2 heads · 32 ctx · 4 B = 256 B per score row → a 512 B binding forces
    // 2-token prefill chunks; logits must not change.
    resident_vs_cpu(false, 2e-3, 512);
}

/// Stream the toy GGUF into a loader in 4 KiB chunks, as the browser does.
fn toy_loader(gpu: &Gpu, bytes: &[u8]) -> Qwen3ResidentLoader {
    let mut stream = TensorStream::new();
    stream.push(bytes).unwrap();
    stream.flush_header().unwrap();
    let mut loader = Qwen3ResidentLoader::new(gpu.clone(), stream.header().unwrap()).unwrap();
    let mut s2 = TensorStream::new();
    for c in bytes.chunks(4096) {
        for t in s2.push(c).unwrap() {
            loader.accept(t).unwrap();
        }
    }
    for t in s2.flush_header().unwrap() {
        loader.accept(t).unwrap();
    }
    s2.finish().unwrap();
    loader
}

#[test]
fn prefill_then_forward_matches_one_forward() {
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the resident qwen3 tests") else { return };
    let bytes = bonsai_toy(false);
    let prompt = [1u32, 5, 9, 3, 14];
    let mut whole = toy_loader(&gpu, &bytes).finish(32, false, u64::MAX).unwrap();
    let want = block_on(gpu.read_f32(&whole.forward(&prompt).unwrap())).unwrap();

    let mut split = toy_loader(&gpu, &bytes).finish(32, false, u64::MAX).unwrap();
    split.prefill(&prompt[..3]).unwrap();
    block_on(gpu.drain()).unwrap();
    assert_eq!(split.n_past(), 3);
    let got = block_on(gpu.read_f32(&split.forward(&prompt[3..]).unwrap())).unwrap();
    let err = max_rel_err(&got, &want);
    assert!(err <= 1e-4, "split prefill rel err {err}");
    assert!(split.prefill_yield_tokens() >= PREFILL_YIELD_CHUNKS);
}

#[test]
fn a_busy_scope_changes_no_logit() {
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the resident qwen3 tests") else { return };
    let bytes = bonsai_toy(false);
    let decode = |kv_f16| {
        let mut model = toy_loader(&gpu, &bytes).finish(32, kv_f16, u64::MAX).unwrap();
        let steps: [&[u32]; 4] = [&[1, 5, 9, 3, 14], &[7], &[2], &[11]];
        steps.map(|toks| block_on(gpu.read_f32(&model.forward(toks).unwrap())).unwrap())
    };
    for kv_f16 in [false, true] {
        let plain = decode(kv_f16);
        let scope = gpu.busy_scope();
        let timed = decode(kv_f16);
        // `None` where the adapter has no timestamp queries.
        assert!(block_on(scope.finish()).is_none_or(|t| !t.is_zero()));
        assert_eq!(timed, plain, "f16 KV {kv_f16}");
    }
}

#[test]
fn assemble_then_allocate_kv_retries_without_reloading() {
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the resident qwen3 tests") else { return };
    let bytes = bonsai_toy(false);
    let mut model = toy_loader(&gpu, &bytes).assemble(false, u64::MAX).unwrap();
    assert_eq!(model.n_ctx(), 0);
    let none = model.forward(&[1]).err().unwrap().to_string();
    assert!(none.starts_with(CONTEXT_EXCEEDED), "{none}");
    // load's retry: a larger context first (clamped to the trained 32), then a smaller one.
    model.allocate_kv(1_000);
    assert_eq!(model.n_ctx(), 32);
    model.forward(&[1, 2]).unwrap();
    model.allocate_kv(8);
    assert_eq!((model.n_ctx(), model.n_past()), (8, 0), "reallocation resets the sequence");
    model.forward(&[1, 2]).unwrap();
    model.release_kv();
    assert_eq!((model.n_ctx(), model.n_past()), (0, 0));
}

#[test]
fn regression_resident_matches_cpu_on_a_yarn_model() {
    // regression: the resident engine built its own frequencies from the base alone, so a
    // fix of the CPU path would not have reached it.
    toys_agree(bonsai_toy_yarn(), false, YARN_TOL, u64::MAX);
}

/// How far the GPU may be from the CPU on the YaRN toy.
const YARN_TOL: f32 = 2e-3;

#[test]
fn regression_a_gpu_that_ignores_yarn_is_outside_the_tolerance() {
    // CPU only: it shows that YARN_TOL can tell the two apart, not what the GPU does. Without
    // the scaling the toy is the plain one, and its logits are 0.079 (relative) from the YaRN
    // toy's as measured on aarch64, 40 times the tolerance of 0.002. What catches a GPU loader
    // without the scaling is regression_resident_matches_cpu_on_a_yarn_model and bfi-core's
    // regression_rope_neox_scales_like_the_cpu, on a GPU only: the lavapipe job.
    let logits = |bytes: Vec<u8>| {
        let model = crate::load_model(&GgufFile::from_bytes("toy.gguf", bytes).unwrap(), Arc::new(CpuBackend)).unwrap();
        let mut state = SeqState::allocate(&model.state_layout());
        model.forward(&[1, 5, 9, 3, 14], &[0, 1, 2, 3, 4], &mut state).unwrap().as_slice().to_vec()
    };
    let [_, yarn] = bonsai_toy_yarn();
    let err = max_rel_err(&logits(bonsai_toy_f32(true)), &logits(yarn));
    assert!(err > 5.0 * YARN_TOL, "without YaRN the toy is only {err} off");
}

fn resident_vs_cpu(kv_f16: bool, tol: f32, max_binding: u64) {
    toys_agree([bonsai_toy(false), bonsai_toy_f32(false)], kv_f16, tol, max_binding);
}

/// The GPU on `bytes` gives the CPU's logits on their F32 `twin`, for a prompt and a step.
fn toys_agree([bytes, twin]: [Vec<u8>; 2], kv_f16: bool, tol: f32, max_binding: u64) {
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the resident qwen3 tests") else { return };

    // The reference is the CPU over the same weights in F32: the resident GPU multiplies
    // raw f32 activations, while the CPU's Q1_0 integer path multiplies a Q8_0 copy of
    // them (pinned per GEMV by bfi-core's `activation_error_bound`), which alone moves
    // this toy's logits ~7e-3.
    let file = GgufFile::from_bytes("toy.gguf", twin).unwrap();
    let cpu_model = crate::load_model(&file, Arc::new(CpuBackend)).unwrap();
    let mut state = SeqState::allocate(&cpu_model.state_layout());
    let prompt = [1u32, 5, 9, 3, 14];
    let pos: Vec<i32> = (0..prompt.len() as i32).collect();
    let want_prompt = cpu_model.forward(&prompt, &pos, &mut state).unwrap();
    let want_step = cpu_model.forward(&[7], &[prompt.len() as i32], &mut state).unwrap();

    let mut model = toy_loader(&gpu, &bytes).finish(32, kv_f16, max_binding).unwrap();
    assert_eq!(model.kv_f16(), kv_f16);
    assert_eq!(model.n_vocab(), 16);

    let got = model.forward(&prompt).unwrap();
    let got = block_on(gpu.read_f32(&got)).unwrap();
    let err = max_rel_err(&got, want_prompt.as_slice());
    assert!(err <= tol, "prompt logits rel err {err}\n{got:?}\n{:?}", want_prompt.as_slice());

    let got = model.forward(&[7]).unwrap();
    let got = block_on(gpu.read_f32(&got)).unwrap();
    let err = max_rel_err(&got, want_step.as_slice());
    assert!(err <= tol, "decode logits rel err {err}");

    let over = model.forward(&[1u32; 32]).err().unwrap().to_string();
    assert!(over.starts_with(CONTEXT_EXCEEDED), "{over}");
}
