//! qwen35 (Bonsai hybrid) model tests, moved out of lib_tests.rs unchanged.

use super::*;
use crate::lora::write_f32_tensors;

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
    assert!(state.host().unwrap().recurrent.iter().any(|r| r.is_some()));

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
    let head = |m: &crate::qwen35::Qwen35Model| std::ptr::eq(crate::decoder::lm_head(&m.output, &m.tok_embd), &m.tok_embd);
    assert!(head(&tied) && !head(&stored));
    let logits = |m: &crate::qwen35::Qwen35Model| {
        let mut state = SeqState::allocate(&m.state_layout());
        let row = m.forward(&[1, 2, 3], &[0, 1, 2], &mut state).unwrap();
        row.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    assert_eq!(logits(&tied), logits(&stored));
}

fn row_bits(l: &Logits) -> Vec<u32> {
    l.as_slice().iter().map(|v| v.to_bits()).collect()
}

fn toy_with_kernel(kernel: u32) -> Box<dyn Model> {
    let (_dir, file) = open_bytes(&qwen35_toy(Some(0.01), kernel));
    load_model(&file, Arc::new(CpuBackend)).unwrap()
}

/// Every position's logits, as bits, of `tokens` forwarded in calls of `lens` tokens;
/// `between` runs on the state after each call.
pub(super) fn logits_in_calls(m: &dyn Model, tokens: &[u32], lens: &[usize], between: impl Fn(&mut SeqState)) -> Vec<Vec<u32>> {
    let mut state = SeqState::allocate(&m.state_layout());
    let mut out = Vec::new();
    for &len in lens {
        let at = state.n;
        let pos: Vec<i32> = (at as i32..(at + len) as i32).collect();
        out.extend(m.forward_each(&tokens[at..at + len], &pos, &mut state).unwrap().iter().map(row_bits));
        between(&mut state);
    }
    out
}

#[test]
fn regression_every_split_of_a_qwen35_prompt_gives_the_prefills_bits() {
    // regression: a delta layer's causal conv saw only the rows of its own call, so the
    // first kernel - 1 tokens after ANY call boundary (a prefill chunk, a decode step, a
    // resumed prefix) lost part of their window. All 64 ways to cut 7 tokens into calls,
    // one token at a time included, with a kernel shorter and longer than the calls.
    let tokens = [1, 2, 3, 0, 2, 1, 3];
    for kernel in [2, 4] {
        let model = toy_with_kernel(kernel);
        let whole = logits_in_calls(model.as_ref(), &tokens, &[7], |_| ());
        for cuts in 0..1u32 << 6 {
            let mut lens = vec![1];
            for i in 0..6 {
                if (cuts >> i) & 1 == 1 {
                    lens.push(1);
                } else {
                    *lens.last_mut().unwrap() += 1;
                }
            }
            assert_eq!(logits_in_calls(model.as_ref(), &tokens, &lens, |_| ()), whole, "kernel {kernel}: calls of {lens:?}");
        }
        // The toy does depend on it: without the history a cut changes the logits.
        let n_layer = model.n_layer();
        let forgetful = logits_in_calls(model.as_ref(), &tokens, &[3, 4], |s| s.host_mut().unwrap().recurrent.truncate(n_layer));
        assert_ne!(forgetful, whole, "kernel {kernel}");
    }
}

#[test]
fn regression_restoring_the_recurrent_list_restores_the_conv_history() {
    // regression: a rejected draft and a prefix-cache hit restore `recurrent` and the fill
    // mark, so the conv history must live there: the tokens after the restore keep the
    // bits of a sequence that never saw the rejected ones.
    let tokens = [1, 2, 3, 0, 2, 1, 3];
    let model = toy_with_kernel(4);
    let whole = logits_in_calls(model.as_ref(), &tokens, &[7], |_| ());
    for at in [1usize, 3, 5] {
        let mut state = SeqState::allocate(&model.state_layout());
        let pos: Vec<i32> = (0..8).collect();
        model.forward(&tokens[..at], &pos[..at], &mut state).unwrap();
        let kept = state.host().unwrap().recurrent.clone();
        model.forward(&[3, 3], &pos[at..at + 2], &mut state).unwrap();
        state.host_mut().unwrap().recurrent = kept;
        state.n = at;
        let rows = model.forward_each(&tokens[at..], &pos[at..7], &mut state).unwrap();
        assert_eq!(rows.iter().map(row_bits).collect::<Vec<_>>(), whole[at..], "resumed at {at}");
    }
}

/// The toy's logits after three tokens.
fn toy_logits(toy: Qwen35Toy) -> Vec<f32> {
    let (_dir, file) = open_bytes(&toy.write());
    let model = load_model(&file, Arc::new(CpuBackend)).unwrap();
    assert_eq!((model.n_layer(), model.mtp_loaded()), (2, 1));
    let mut state = SeqState::allocate(&model.state_layout());
    model.forward(&[1, 2, 3], &[0, 1, 2], &mut state).unwrap().values
}

#[test]
fn regression_a_converted_qwen35_loads_with_fused_or_separate_projections() {
    // regression: a delta layer asked for `attn_q` / `attn_output` and every layer for
    // `ffn_norm`, which a converted GGUF does not have, so none loaded. Its projections
    // may also be fused, and `block_count` includes the MTP block, which is not run.
    for v_heads in [1, 2] {
        let toy = |fused| Qwen35Toy { output: Some(0.01), kernel: 4, v_heads, fused };
        let (separate, fused) = (toy_logits(toy(false)), toy_logits(toy(true)));
        assert!(separate.iter().all(|v| v.is_finite()));
        for (a, b) in separate.iter().zip(&fused) {
            assert!((a - b).abs() <= 1e-5 * (1.0 + a.abs()), "{v_heads} V heads: {a} != {b}");
        }
    }
}

#[test]
fn regression_embed_ids_empties_the_recurrent_state_too() {
    // regression: `embed_ids` set the fill mark to 0 but kept the delta layers' state and
    // conv history, so what followed depended on the tokens forwarded before it.
    let model = toy_with_kernel(4);
    let (ids, pos) = ([2, 0, 1], [0, 1, 2]);
    let mut fresh = SeqState::allocate(&model.state_layout());
    let want = model.forward(&ids, &pos, &mut fresh).unwrap();
    let mut used = SeqState::allocate(&model.state_layout());
    model.forward(&[1, 2, 3, 3], &[0, 1, 2, 3], &mut used).unwrap();
    // qwen35 has no embedding pass, so this stops right after emptying the state.
    assert!(crate::embed_ids(model.as_ref(), &ids, &mut used).is_err());
    assert_eq!(used.n, 0);
    assert_eq!(row_bits(&model.forward(&ids, &pos, &mut used).unwrap()), row_bits(&want));
}

/// What the file load and the streamed one each say to a rank-1 adapter on `module` of
/// `layer`, of `rows` rows.
fn refusals(toy: &Qwen35Toy, layer: usize, module: &str, rows: usize) -> [Option<LoraError>; 2] {
    let key = |half: &str| format!("model.layers.{layer}.self_attn.{module}.lora_{half}.weight");
    let (a, b) = (key("A"), key("B"));
    let config = LoraConfig { r: 1, alpha: 1.0, rslora: false, target_modules: None, base_model: None };
    let halves = [(a.as_str(), vec![1, 8], vec![0.5; 8]), (b.as_str(), vec![rows, 1], vec![0.5; rows])];
    let adapter = LoraAdapter::from_parts(config, &write_f32_tensors(&halves)).unwrap();
    let bytes = toy.write();
    let (_dir, file) = open_bytes(&bytes);
    let errors = [
        load_model_with(&file, Arc::new(CpuBackend), Some(&adapter)).err(),
        crate::test_fixtures::stream_session(&bytes, Some(&adapter), 8).err(),
    ];
    errors.map(|e| e.map(|e| LoraError::in_chain(&e).cloned().unwrap_or_else(|| panic!("not a refusal: {e:#}"))))
}

#[test]
fn regression_a_delta_layer_has_no_query_projection() {
    // regression: its `attn_qkv` was taken for the one a full layer's Q, K and V may be fused in.
    for fused in [false, true] {
        let toy = Qwen35Toy { output: None, kernel: 4, v_heads: 2, fused };
        for module in ["q_proj", "k_proj", "v_proj"] {
            for error in refusals(&toy, 0, module, 4) {
                assert!(matches!(&error, Some(LoraError::MissingTensor { .. })), "{module}, fused {fused}: {error:?}");
            }
        }
    }
}

#[test]
fn regression_a_part_of_a_fused_matrix_has_the_bases_rows() {
    // regression: fewer K rows were added further down, to V's.
    for fused in [false, true] {
        let toy = Qwen35Toy { output: None, kernel: 4, v_heads: 2, fused };
        for (module, rows) in [("q_proj", 16), ("k_proj", 4), ("v_proj", 4)] {
            assert_eq!(refusals(&toy, 1, module, rows), [None, None], "{module}, fused {fused}");
            for error in refusals(&toy, 1, module, rows / 2) {
                assert!(matches!(&error, Some(LoraError::ShapeMismatch { base_out, .. }) if *base_out == rows), "{module}, fused {fused}: {error:?}");
            }
        }
    }
}

#[test]
fn regression_a_streamed_qwen35_takes_fused_projections_and_an_mtp_block() {
    // regression: BfiEngine refused qwen35, whose projections a file may fuse.
    for fused in [false, true] {
        let bytes = Qwen35Toy { output: None, kernel: 4, v_heads: 2, fused }.write();
        let (_dir, file) = open_bytes(&bytes);
        let model = load_model(&file, Arc::new(CpuBackend)).unwrap();
        let want = logits_in_calls(model.as_ref(), &[1, 2, 3], &[3], |_| ());
        let mut session = crate::test_fixtures::stream_session(&bytes, None, 8).unwrap();
        let got = [1, 2, 3].map(|t| session.forward(&[t]).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(got.to_vec(), want, "fused {fused}");
    }
}
