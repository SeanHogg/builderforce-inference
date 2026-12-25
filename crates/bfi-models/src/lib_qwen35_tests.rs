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
    let head = |m: &crate::qwen35::Qwen35Model| std::ptr::eq(crate::decoder::lm_head(&m.output, &m.tok_embd), &m.tok_embd);
    assert!(head(&tied) && !head(&stored));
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
        let same = conv_qkv(&CpuBackend, None, given, &mut None).unwrap();
        assert_eq!(same.each_ref().map(|x| as_f32(x).unwrap().as_ptr()), at, "t={t}: the same buffers");

        let [q, k, v] = qkv();
        let rows = (0..t).flat_map(|r| {
            [(&q, dq), (&k, dkv), (&v, dkv)].into_iter().flat_map(move |(x, d)| as_f32(x).unwrap()[r * d..(r + 1) * d].to_vec())
        });
        let joined = f32_tensor(vec![t, dq + 2 * dkv], rows.collect());
        let kernel = f32_tensor(vec![2], vec![0.75, 0.25]);
        let want = split_last(&CpuBackend.conv1d_causal(&joined, &kernel).unwrap(), &[dq, dkv, dkv]).unwrap();
        let got = conv_qkv(&CpuBackend, Some(&kernel), qkv(), &mut None).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.shape, w.shape);
            assert_eq!(bits(g), bits(w), "t={t}");
        }
    }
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
fn logits_in_calls(m: &dyn Model, tokens: &[u32], lens: &[usize], between: impl Fn(&mut SeqState)) -> Vec<Vec<u32>> {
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
        let forgetful = logits_in_calls(model.as_ref(), &tokens, &[3, 4], |s| s.recurrent.truncate(n_layer));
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
        let kept = state.recurrent.clone();
        model.forward(&[3, 3], &pos[at..at + 2], &mut state).unwrap();
        (state.recurrent, state.n) = (kept, at);
        let rows = model.forward_each(&tokens[at..], &pos[at..7], &mut state).unwrap();
        assert_eq!(rows.iter().map(row_bits).collect::<Vec<_>>(), whole[at..], "resumed at {at}");
    }
}

#[test]
fn regression_conv_qkv_keeps_kernel_minus_one_rows_however_it_is_called() {
    // The conv step alone, at lengths below and above the kernel, for a shared and a
    // per-channel kernel; the history never grows past kernel - 1 rows.
    use crate::qwen35::conv_qkv;
    use crate::test_fixtures::pattern;
    use crate::tutil::{as_f32, f32_tensor, rows};
    let k = 4;
    let kernels = [f32_tensor(vec![k], pattern(k, 7)), f32_tensor(vec![16, k], pattern(16 * k, 8))];
    for kernel in &kernels {
        for n in [2usize, 3, 4, 7, 40] {
            let qkv = [(8, 1), (4, 2), (4, 3)].map(|(d, seed)| f32_tensor(vec![n, d], pattern(n * d, seed)));
            // Q, K and V bits of the whole sequence, in calls of `lens` tokens in turn.
            let run = |lens: &[usize]| {
                let (mut out, mut history, mut at) = ([(); 3].map(|_| Vec::new()), None, 0);
                for &len in lens.iter().cycle() {
                    let to = (at + len).min(n);
                    let part = qkv.each_ref().map(|x| rows(x, at..to).unwrap());
                    let mixed = conv_qkv(&CpuBackend, Some(kernel), part, &mut history).unwrap();
                    for (o, x) in out.iter_mut().zip(&mixed) {
                        o.extend(as_f32(x).unwrap().iter().map(|v| v.to_bits()));
                    }
                    at = to;
                    assert_eq!(history.as_ref().map(|h| h.shape.clone()), Some(vec![at.min(k - 1), 16]));
                    if at == n {
                        return out;
                    }
                }
                unreachable!("every call takes a token")
            };
            let whole = run(&[n]);
            for lens in [&[1][..], &[2], &[1, 3, 5], &[6, 1]] {
                assert_eq!(run(lens), whole, "n={n} kernel {:?} calls of {lens:?}", kernel.shape);
            }
        }
    }
}
