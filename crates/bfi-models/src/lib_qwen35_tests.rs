//! qwen35 (Bonsai hybrid) model tests, moved out of lib_tests.rs unchanged.

use super::*;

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
