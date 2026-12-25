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

#[test]
fn regression_a_tied_qwen35_head_is_the_embedding_not_a_copy() {
    // regression: without `output.weight` the loader cloned the token embedding, so a tied
    // model held its largest matrix twice. The head borrows the embedding, whatever its
    // size, and gives the logits of a model that stores the same values as its output.
    let load = |output| {
        let (_dir, file) = open_bytes(&qwen35_with_output(output));
        crate::qwen35::Qwen35Model::load(&file, Arc::new(CpuBackend), None).unwrap()
    };
    let (tied, stored) = (load(None), load(Some(0.02)));
    assert!(std::ptr::eq(tied.lm_head(), &tied.tok_embd));
    assert!(!std::ptr::eq(stored.lm_head(), &stored.tok_embd));
    let logits = |m: &crate::qwen35::Qwen35Model| {
        let mut state = SeqState::allocate(&m.state_layout());
        let row = m.forward(&[1, 2, 3], &[0, 1, 2], &mut state).unwrap();
        row.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    assert_eq!(logits(&tied), logits(&stored));
}

#[test]
fn regression_a_delta_layer_without_a_conv_does_not_copy_its_qkv() {
    // regression: Q, K and V were joined (Q copied twice) and split again even when no
    // conv runs over them: 3 passes over every value. They now pass by move; the conv path
    // joins them in one pass and gives the bits of convolving the joined rows.
    use crate::qwen35::conv_qkv;
    use crate::tutil::{as_f32, f32_tensor, split_last};
    for t in [1, 16, 256] {
        let (dq, dkv) = (8, 4);
        let part = |d: usize, seed| f32_tensor(vec![t, d], crate::test_fixtures::pattern(t * d, seed));
        let qkv = || [part(dq, 1), part(dkv, 2), part(dkv, 3)];
        let bits = |x: &bfi_core::Tensor| as_f32(x).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();

        let given = qkv();
        let at = given.each_ref().map(|x| as_f32(x).unwrap().as_ptr());
        let same = conv_qkv(&CpuBackend, None, given).unwrap();
        assert_eq!(same.each_ref().map(|x| as_f32(x).unwrap().as_ptr()), at, "t={t}: the same buffers");

        let [q, k, v] = qkv();
        let rows = (0..t).flat_map(|r| {
            [(&q, dq), (&k, dkv), (&v, dkv)].into_iter().flat_map(move |(x, d)| as_f32(x).unwrap()[r * d..(r + 1) * d].to_vec())
        });
        let joined = f32_tensor(vec![t, dq + 2 * dkv], rows.collect());
        let kernel = f32_tensor(vec![2], vec![0.75, 0.25]);
        let want = split_last(&CpuBackend.conv1d_causal(&joined, &kernel).unwrap(), &[dq, dkv, dkv]).unwrap();
        let got = conv_qkv(&CpuBackend, Some(&kernel), qkv()).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.shape, w.shape);
            assert_eq!(bits(g), bits(w), "t={t}");
        }
    }
}
