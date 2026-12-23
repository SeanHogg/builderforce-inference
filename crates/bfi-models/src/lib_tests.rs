//! Tests of the architecture registry and the models through it (synthetic GGUFs).

use super::*;
use std::collections::BTreeMap;
use std::sync::Arc;

use bfi_core::{Backend, CpuBackend, DType};
use bfi_gguf::writer::write_gguf;
use bfi_gguf::{MetaValue, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

#[path = "lib_fixtures.rs"]
mod fixtures;
use fixtures::*;

#[test]
fn registry_lookup_by_architecture_name() {
    let arch = architecture_for("qwen3").expect("qwen3 must self-register via inventory");
    assert_eq!(arch.name(), "qwen3");
    assert_eq!(QWEN3.name(), "qwen3");
    assert_eq!(QWEN3_ARCH, "qwen3");
    assert_eq!(
        architecture_for(QWEN3_ARCH).map(|a| a.name()),
        Some("qwen3"),
        "QWEN3_ARCH alias must resolve through architecture_for"
    );
    assert_eq!(architecture_for(QWEN3.name()).map(|a| a.name()), Some("qwen3"));
    let q35 = architecture_for("qwen35").expect("qwen35 must self-register via inventory");
    assert_eq!(q35.name(), "qwen35");
    assert_eq!(QWEN35.name(), "qwen35");
    assert!(architecture_for("llama").is_none());
    assert!(architecture_for("").is_none());
    assert!(architecture_for("qwen").is_none());
    assert!(architecture_for("Qwen3").is_none());
    let mut known: Vec<&str> = inventory::iter::<ArchReg>
        .into_iter()
        .map(|r| r.0.name())
        .collect();
    known.sort();
    assert_eq!(known, vec!["qwen3", "qwen35"]);
}

#[test]
fn qwen3_from_gguf_synthetic_header() {
    let bytes = synthetic_qwen3();
    let (_dir, file) = open_bytes(&bytes);
    assert_eq!(file.header().architecture(), Some("qwen3"));

    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = architecture_for("qwen3")
        .unwrap()
        .load_gguf(&file, backend.clone())
        .expect("qwen3 from_gguf on synthetic header");
    assert_eq!(model.architecture(), "qwen3");
    assert_eq!(model.n_layer(), 1);
    assert_eq!(model.n_embd(), 8);
    assert_eq!(model.n_vocab(), 4);
    assert_eq!(model.n_ctx(), 8);
    assert_eq!(model.n_head(), 2);
    assert_eq!(model.n_head_kv(), 1);
    assert_eq!(model.head_dim(), 4);

    let layout = model.state_layout();
    assert_eq!(layout.n_layer, 1);
    assert_eq!(layout.n_ctx, 8);
    assert_eq!(layout.n_head_kv, 1);
    assert_eq!(layout.head_dim, 4);
    assert_eq!(layout.n_recurrent, 0);

    let loaded = load_model(&file, backend).expect("load_model dispatches on general.architecture");
    assert_eq!(loaded.architecture(), "qwen3");
}

#[test]
fn qwen3_forward_prompt_then_decode() {
    let bytes = synthetic_qwen3();
    let (_dir, file) = open_bytes(&bytes);
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = load_model(&file, backend).unwrap();
    let mut state = SeqState::allocate(&model.state_layout());

    let logits1 = model
        .forward(&[1, 2], &[0, 1], &mut state)
        .expect("prompt forward");
    assert_eq!(state.n, 2);
    assert_eq!(logits1.n_vocab(), 4);
    assert!(logits1.as_slice().iter().all(|v| v.is_finite()));

    let logits2 = model
        .forward(&[3], &[2], &mut state)
        .expect("decode forward with KV cache");
    assert_eq!(state.n, 3);
    assert_eq!(logits2.n_vocab(), 4);
    assert!(logits2.as_slice().iter().all(|v| v.is_finite()));
}

#[test]
fn load_model_rejects_unregistered_architecture() {
    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".into(), meta_str("llama"));
    let bytes = write_gguf(&meta, &[]).unwrap();
    let (_dir, file) = open_bytes(&bytes);
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let err = match load_model(&file, backend) {
        Ok(_) => panic!("expected unregistered architecture to fail"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("llama"), "{err}");
    assert!(err.contains("qwen3"), "{err}");
    assert!(err.contains("qwen35"), "{err}");
}

#[test]
fn qwen35_from_gguf_synthetic_header() {
    let bytes = synthetic_qwen35();
    let (_dir, file) = open_bytes(&bytes);
    assert_eq!(file.header().architecture(), Some("qwen35"));

    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = architecture_for("qwen35")
        .unwrap()
        .load_gguf(&file, backend.clone())
        .expect("qwen35 from_gguf on synthetic header");
    assert_eq!(model.architecture(), "qwen35");
    assert_eq!(model.n_layer(), 2);
    assert_eq!(model.n_embd(), 8);
    assert_eq!(model.n_vocab(), 4);
    assert_eq!(model.n_ctx(), 8);
    assert_eq!(model.n_head(), 2);
    assert_eq!(model.n_head_kv(), 1);
    assert_eq!(model.head_dim(), 4);
    assert_eq!(model.mtp_loaded(), 1);

    let layout = model.state_layout();
    assert_eq!(layout.n_layer, 2);
    assert_eq!(layout.n_ctx, 8);
    assert_eq!(layout.n_head_kv, 1);
    assert_eq!(layout.head_dim, 4);
    assert_eq!(layout.n_recurrent, 1);
    assert_eq!(layout.recurrent_shape, [1, 4, 4]);

    let loaded = load_model(&file, backend).expect("load_model dispatches on general.architecture");
    assert_eq!(loaded.architecture(), "qwen35");
    assert_eq!(loaded.mtp_loaded(), 1);
}

#[test]
fn qwen35_forward_prompt_then_decode() {
    let bytes = synthetic_qwen35();
    let (_dir, file) = open_bytes(&bytes);
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = load_model(&file, backend).unwrap();
    let mut state = SeqState::allocate(&model.state_layout());
    assert!(state.recurrent.iter().any(|r| r.is_some()));

    let logits1 = model
        .forward(&[1, 2], &[0, 1], &mut state)
        .expect("prompt forward");
    assert_eq!(state.n, 2);
    assert_eq!(logits1.n_vocab(), 4);
    assert!(logits1.as_slice().iter().all(|v| v.is_finite()));

    let logits2 = model
        .forward(&[3], &[2], &mut state)
        .expect("decode forward with KV + recurrent state");
    assert_eq!(state.n, 3);
    assert_eq!(logits2.n_vocab(), 4);
    assert!(logits2.as_slice().iter().all(|v| v.is_finite()));
}

#[test]
fn qwen3_architecture_for_still_resolves() {
    let arch = architecture_for("qwen3").expect("qwen3 must self-register via inventory");
    assert_eq!(arch.name(), "qwen3");
    assert_eq!(QWEN3.name(), "qwen3");
    assert_eq!(QWEN3_ARCH, "qwen3");
}

/// Incremental decode last-token logits must match a one-shot prompt (KV cache).
#[test]
fn qwen3_decode_logits_match_full_prompt() {
    let bytes = synthetic_qwen3();
    let (_dir, file) = open_bytes(&bytes);
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = load_model(&file, backend).unwrap();
    assert_eq!(model.architecture(), "qwen3");

    let mut full = SeqState::allocate(&model.state_layout());
    let logits_full = model
        .forward(&[1, 2, 3], &[0, 1, 2], &mut full)
        .expect("full prompt");
    assert_eq!(full.n, 3);
    assert_finite_logits(&logits_full, 4);

    let mut inc = SeqState::allocate(&model.state_layout());
    let _ = model
        .forward(&[1, 2], &[0, 1], &mut inc)
        .expect("prompt prefix");
    let logits_inc = model
        .forward(&[3], &[2], &mut inc)
        .expect("decode last token");
    assert_eq!(inc.n, 3);
    assert_finite_logits(&logits_inc, 4);

    let a = logits_full.as_slice();
    let b = logits_inc.as_slice();
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= 1e-4,
            "logit {i}: full={x} incremental={y}"
        );
    }
}

/// One batched `forward_each` = the logits token-by-token decode would produce at
/// every position (what speculative verification relies on), and the state advances
/// identically.
#[test]
fn qwen3_forward_each_matches_incremental_decode() {
    let bytes = synthetic_qwen3_two_layer();
    let (_dir, file) = open_bytes(&bytes);
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = load_model(&file, backend).unwrap();

    let mut batched = SeqState::allocate(&model.state_layout());
    let _ = model.forward(&[1, 2], &[0, 1], &mut batched).unwrap();
    let rows = model
        .forward_each(&[3, 0, 2], &[2, 3, 4], &mut batched)
        .expect("batched verify");
    assert_eq!(rows.len(), 3);
    assert_eq!(batched.n, 5);

    let mut inc = SeqState::allocate(&model.state_layout());
    let _ = model.forward(&[1, 2], &[0, 1], &mut inc).unwrap();
    for (i, (&tok, p)) in [3u32, 0, 2].iter().zip(2..).enumerate() {
        let one = model.forward(&[tok], &[p], &mut inc).unwrap();
        assert_finite_logits(&rows[i], 4);
        for (j, (x, y)) in rows[i].as_slice().iter().zip(one.as_slice()).enumerate() {
            assert!((x - y).abs() <= 1e-4, "row {i} logit {j}: batched={x} incremental={y}");
        }
    }
    assert_eq!(inc.n, 5);
}

/// The decode invariant end to end: a prefill of n tokens gives, row for row, the
/// bits n single-token decodes give (fused gemv vs multi-token matmuls, in-place
/// attention at tq = n vs tq = 1), in parallel and single-threaded alike.
#[test]
fn regression_qwen3_prefill_rows_equal_single_token_decodes_bit_for_bit() {
    // Every KV cache type (an explicit kv_dtype per run, asserted on the allocated
    // state): the f32 toy (head dim 4, context 8: f32 / f16) and the Bonsai-shaped toy (head dim
    // 64: f32 / f16 / q8_0, 20 tokens so the prefill is not decode-sized).
    let toys = [(synthetic_qwen3_two_layer(), vec![DType::F32, DType::F16]), (crate::test_fixtures::bonsai_toy(false), vec![DType::F32, DType::F16, DType::Q8_0])];
    let bits = |l: &Logits| l.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (bytes, kv_dtypes) in toys {
        let (_dir, file) = open_bytes(&bytes);
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
        let model = load_model(&file, backend).unwrap();
        let vocab = model.n_vocab().min(16) as u32;
        let n = 20.min(model.state_layout().n_ctx) as u32;
        let tokens: Vec<u32> = (0..n).map(|i| (i * 7 + 1) % vocab).collect();
        let pos: Vec<i32> = (0..n as i32).collect();
        for kv_dtype in kv_dtypes {
            let layout = StateLayout { kv_dtype, ..model.state_layout() };
            let run = || {
                let mut batched = SeqState::allocate(&layout);
                assert_eq!(batched.k[0].dtype, kv_dtype, "the state is allocated in the requested type");
                let rows = model.forward_each(&tokens, &pos, &mut batched).unwrap();
                let mut inc = SeqState::allocate(&layout);
                let one: Vec<Logits> = tokens.iter().zip(&pos).map(|(&t, &p)| model.forward(&[t], &[p], &mut inc).unwrap()).collect();
                for (i, (r, o)) in rows.iter().zip(&one).enumerate() {
                    assert_eq!(bits(r), bits(o), "{kv_dtype:?} token {i}: prefill row != decode");
                }
                rows.iter().map(bits).collect::<Vec<_>>()
            };
            let parallel = run();
            let sequential = bfi_core::with_sequential(run);
            assert_eq!(parallel, sequential, "{kv_dtype:?}: thread count changes no bit");
        }
    }
}

#[test]
fn qwen35_forward_each_last_row_is_forward() {
    let bytes = synthetic_qwen35();
    let (_dir, file) = open_bytes(&bytes);
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = load_model(&file, backend).unwrap();
    let mut a = SeqState::allocate(&model.state_layout());
    let rows = model.forward_each(&[1, 2, 3], &[0, 1, 2], &mut a).unwrap();
    let mut b = SeqState::allocate(&model.state_layout());
    let last = model.forward(&[1, 2, 3], &[0, 1, 2], &mut b).unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!((a.n, b.n), (3, 3));
    for (x, y) in rows[2].as_slice().iter().zip(last.as_slice()) {
        assert!((x - y).abs() <= 1e-5, "batched={x} forward={y}");
    }
}

#[test]
fn qwen3_two_layer_forward_prompt_then_decode() {
    let bytes = synthetic_qwen3_two_layer();
    let (_dir, file) = open_bytes(&bytes);
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = load_model(&file, backend).unwrap();
    assert_eq!(model.n_layer(), 2);
    assert_eq!(model.state_layout().n_layer, 2);
    assert_eq!(model.state_layout().n_recurrent, 0);
    let mut state = SeqState::allocate(&model.state_layout());
    assert_eq!(state.k.len(), 2);
    assert!(state.recurrent.iter().all(|r| r.is_none()));

    let logits1 = model
        .forward(&[1, 2], &[0, 1], &mut state)
        .expect("two-layer prompt");
    assert_eq!(state.n, 2);
    assert_finite_logits(&logits1, 4);

    let logits2 = model
        .forward(&[3], &[2], &mut state)
        .expect("two-layer decode");
    assert_eq!(state.n, 3);
    assert_finite_logits(&logits2, 4);
}

#[test]
fn qwen3_tied_output_forward_finite() {
    let bytes = synthetic_qwen3_tied_output();
    let (_dir, file) = open_bytes(&bytes);
    assert!(file.tensor_info("output.weight").is_err());
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = load_model(&file, backend).expect("tied output falls back to token_embd");
    assert_eq!(model.n_vocab(), 4);
    let mut state = SeqState::allocate(&model.state_layout());
    let logits = model
        .forward(&[1, 2], &[0, 1], &mut state)
        .expect("tied-output forward");
    assert_finite_logits(&logits, 4);
}

#[test]
fn qwen3_q8_0_q4_k_q6_k_load_and_forward() {
    let bytes = synthetic_qwen3_quant_mix();
    let (_dir, file) = open_bytes(&bytes);
    assert_eq!(
        file.tensor_info("blk.0.attn_q.weight").unwrap().ggml_type,
        TYPE_Q8_0
    );
    assert_eq!(
        file.tensor_info("blk.0.ffn_gate.weight").unwrap().ggml_type,
        TYPE_Q4_K
    );
    assert_eq!(
        file.tensor_info("blk.0.ffn_up.weight").unwrap().ggml_type,
        TYPE_Q6_K
    );
    assert_eq!(
        file.tensor_info("blk.0.ffn_down.weight").unwrap().ggml_type,
        TYPE_Q4_K
    );

    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = architecture_for("qwen3")
        .unwrap()
        .load_gguf(&file, backend)
        .expect("qwen3 loads Q8_0 / Q4_K / Q6_K weights");
    assert_eq!(model.architecture(), "qwen3");
    assert_eq!(model.n_embd(), 8);
    let mut state = SeqState::allocate(&model.state_layout());
    let logits1 = model
        .forward(&[1, 2], &[0, 1], &mut state)
        .expect("quant prompt");
    assert_eq!(state.n, 2);
    assert_finite_logits(&logits1, 4);
    let logits2 = model
        .forward(&[3], &[2], &mut state)
        .expect("quant decode");
    assert_eq!(state.n, 3);
    assert_finite_logits(&logits2, 4);
}

#[test]
fn qwen3_rejects_empty_tokens_and_kv_overflow() {
    let bytes = synthetic_qwen3();
    let (_dir, file) = open_bytes(&bytes);
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = load_model(&file, backend).unwrap();
    let mut state = SeqState::allocate(&model.state_layout());
    let empty = model.forward(&[], &[], &mut state).unwrap_err().to_string();
    assert!(empty.contains("empty"), "{empty}");

    let fill = model
        .forward(&[0, 1, 2, 3, 0, 1, 2, 3], &[0, 1, 2, 3, 4, 5, 6, 7], &mut state)
        .expect("fill n_ctx=8");
    assert_eq!(state.n, 8);
    assert_finite_logits(&fill, 4);
    let overflow = model
        .forward(&[1], &[8], &mut state)
        .unwrap_err()
        .to_string();
    assert!(overflow.contains("overflow") || overflow.contains("n_ctx"), "{overflow}");
}

#[test]
fn qwen3_rejects_moe_expert_count() {
    let mut meta = qwen3_toy_meta(1, 16);
    meta.insert("qwen3.expert_count".into(), MetaValue::U32(8));
    let mut tensors = vec![
        f32_write("token_embd.weight", vec![8, 4], 0.02),
        ones_write("output_norm.weight", vec![8]),
        f32_write("output.weight", vec![8, 4], 0.01),
    ];
    tensors.extend(qwen3_dense_layer_f32(0, 16));
    let bytes = write_gguf(&meta, &tensors).unwrap();
    let (_dir, file) = open_bytes(&bytes);
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let err = match architecture_for("qwen3")
        .unwrap()
        .load_gguf(&file, backend)
    {
        Ok(_) => panic!("expected moe load to fail"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("qwen3moe") || err.contains("expert_count"), "{err}");
}
