use super::*;
use crate::tutil::zeros_f32;

const DIMS: LayerDims = LayerDims { n_embd: 4, n_ff: 6, n_head: 2, n_head_kv: 1, head_dim: 2 };

impl DenseWeights {
    fn ffn(&self, b: &dyn Backend, x: &Tensor, eps: f32) -> anyhow::Result<Tensor> {
        self.ffn_with(b, x, eps, Act::SwiGlu, None, &mut Vec::new())
    }
}

fn f32s(shape: Vec<usize>, seed: usize) -> Tensor {
    let n = shape.iter().product();
    crate::tutil::f32_tensor(shape, crate::test_fixtures::pattern(n, seed))
}

/// A one-layer F32 K/V state of [`DIMS`] with room for 8 tokens, `n` of them past.
fn state_at(n: usize) -> SeqState {
    let mut state = SeqState::allocate(&crate::StateLayout {
        n_layer: 1,
        n_ctx: 8,
        n_head_kv: 1,
        head_dim: 2,
        kv_values: Default::default(),
        n_recurrent: 0,
        recurrent_shape: [0; 3],
        kv_dtype: bfi_core::DType::F32,
    });
    state.n = n;
    state
}

/// [`layer`] 0 with FFN weights that are not all zero.
fn ffn_layer() -> DenseWeights {
    let mut w = layer(0);
    (w.ffn_norm, w.gate, w.up, w.down) = (f32s(vec![4], 1), f32s(vec![6, 4], 2), f32s(vec![6, 4], 3), f32s(vec![4, 6], 4));
    w
}

#[test]
fn ffn_is_x_plus_down_of_swiglu_of_the_normed_rows() {
    let b = bfi_core::CpuBackend;
    let w = ffn_layer();
    let x = f32s(vec![2, 4], 5);
    let got = w.ffn(&b, &x, 1e-6).unwrap();
    let h = b.rms_norm(&x, &w.ffn_norm, 1e-6).unwrap();
    let want = b.matmul_add(&w.down, &b.matmul_swiglu(&w.gate, &w.up, &h).unwrap(), &x).unwrap();
    assert_eq!(tutil::as_f32(&got).unwrap(), tutil::as_f32(&want).unwrap());
}

#[test]
fn regression_f32_hidden_rows_are_not_kept_as_the_spare_memory() {
    // regression: the composed fallback cannot write into a spare, so keeping its hidden
    // rows only held them until the next layer freed them.
    let b = bfi_core::CpuBackend;
    let w = ffn_layer();
    let x = f32s(vec![2, 4], 5);
    let mut spare = vec![f32::NAN; 40];
    let got = w.ffn_with(&b, &x, 1e-6, Act::SwiGlu, None, &mut spare).unwrap();
    assert_eq!(tutil::as_f32(&got).unwrap(), tutil::as_f32(&w.ffn(&b, &x, 1e-6).unwrap()).unwrap());
    assert_eq!(spare.capacity(), 0);
}

#[test]
fn regression_quantized_hidden_rows_stay_in_one_spare_buffer_across_calls() {
    // regression: each layer's multi-token hidden rows took new memory from the system.
    use bfi_core::DType;
    let b = bfi_core::CpuBackend;
    let (n_tokens, n_ff, n_embd) = (3, 32, 256);
    let packed = |seed| {
        let bytes = bfi_gguf::synthetic_blocks(bfi_gguf::TYPE_Q4_K, n_ff, seed).unwrap();
        b.upload_quant(&[n_ff, n_embd], DType::Q4_K, &bytes).unwrap()
    };
    let (gate, up) = (packed(2), packed(3));
    if !matches!(gate.storage, Storage::Interleaved(_)) {
        bfi_core::skip_test("no weight is stored in groups here");
        return;
    }
    let (norm, down) = (f32s(vec![n_embd], 1), f32s(vec![n_embd, n_ff], 4));
    let ffn = Ffn { norm: &norm, gate: &gate, up: &up, down: &down, folds: [None, None] };
    let x = f32s(vec![n_tokens, n_embd], 5);
    let bits = |t: &Tensor| tutil::as_f32(t).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let h = b.rms_norm(&x, &norm, 1e-6).unwrap();
    let want = bits(&b.matmul_add(&down, &b.matmul_swiglu(&gate, &up, &h).unwrap(), &x).unwrap());

    let mut spare = vec![f32::NAN; n_tokens * n_ff];
    let at = spare.as_ptr();
    for call in 0..2 {
        let got = ffn.run(&b, &x, 1e-6, Act::SwiGlu, None, &mut spare).unwrap();
        assert_eq!(bits(&got), want, "call {call}");
        assert_eq!((spare.as_ptr(), spare.len()), (at, n_tokens * n_ff), "call {call}");
    }
}

#[test]
fn regression_hidden_rows_no_later_layer_would_use_are_not_kept() {
    // regression: GeGLU, which never takes the spare, and one-token passes, whose GEMV makes
    // its own output, held a layer's hidden rows until the next layer replaced them.
    let b = bfi_core::CpuBackend;
    let w = ffn_layer();
    for (act, t) in [(Act::GeGluTanh, 1), (Act::GeGluTanh, 2), (Act::SwiGlu, 1)] {
        let mut spare = Vec::new();
        w.ffn_with(&b, &f32s(vec![t, 4], 5), 1e-6, act, None, &mut spare).unwrap();
        assert_eq!(spare.capacity(), 0, "{act:?} t={t}");
    }
}

#[test]
fn full_attention_caches_k_v_at_n_and_returns_the_joined_heads() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let b = bfi_core::CpuBackend;
    let mut state = state_at(3);
    let (q, k, v) = (f32s(vec![2, 4], 1), f32s(vec![2, 2], 2), f32s(vec![2, 2], 3));
    let want_v = tutil::as_f32(&v).unwrap().to_vec();
    let ones = crate::tutil::ones_f32(vec![2]);
    let ropes = AtomicUsize::new(0);
    let rope = |_: &mut Tensor| {
        ropes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    };
    let norm = QkNorm { q: &ones, k: &ones, eps: 1e-6 };
    let out = DIMS.full_attention(&b, [q, k, v], norm, rope, &mut state, 0).unwrap();
    assert_eq!(tutil::shape_of(&out), [2, 4], "[t, n_head × head_dim]");
    assert_eq!(ropes.load(Ordering::Relaxed), 2, "RoPE on Q, then on K");
    assert_eq!(&tutil::as_f32(&state.host().unwrap().v[0]).unwrap()[6..10], &want_v[..], "V lands at rows n..n+t");
    assert_eq!(state.n, 3, "the caller advances n after every layer");
}

#[test]
fn regression_the_q_scale_multiplies_q_after_its_norm_and_rope() {
    // regression: gemma3 27B's Q scale was only tested as a parsed number. `attend`
    // must apply it to Q alone, after the norm (which would cancel it) and RoPE. The
    // stand-in RoPE adds a constant, so scaling before it gives other bits.
    let b = bfi_core::CpuBackend;
    let (t, n_past, s) = (2, 3, 0.5f32);
    let qkv = || [f32s(vec![t, 4], 1), f32s(vec![t, 2], 2), f32s(vec![t, 2], 3)];
    let (qn, kn) = (f32s(vec![2], 4), f32s(vec![2], 5));
    let rope = |x: &mut Tensor| -> anyhow::Result<()> {
        x.as_f32_mut()?.iter_mut().for_each(|v| *v += 0.25);
        Ok(())
    };
    let bits = |x: &Tensor| tutil::as_f32(x).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let attended = |q_scale: Option<f32>| {
        let mut state = state_at(n_past);
        let opts = Attend { norm: Some(QkNorm { q: &qn, k: &kn, eps: 1e-6 }), window: None, q_scale };
        bits(&DIMS.attend(&b, qkv(), opts, rope, &mut state, 0).unwrap())
    };

    let [q, k, v] = qkv();
    let mut q = b.rms_norm(&tutil::reshape(q, vec![t, 2, 2]).unwrap(), &qn, 1e-6).unwrap();
    let mut k = b.rms_norm(&tutil::reshape(k, vec![t, 1, 2]).unwrap(), &kn, 1e-6).unwrap();
    rope(&mut q).unwrap();
    rope(&mut k).unwrap();
    q.as_f32_mut().unwrap().iter_mut().for_each(|x| *x *= s);
    let (mut kc, mut vc) = (zeros_f32(vec![8, 1, 2]), zeros_f32(vec![8, 1, 2]));
    b.kv_store(&mut kc, n_past, &k).unwrap();
    b.kv_store(&mut vc, n_past, &tutil::reshape(v, vec![t, 1, 2]).unwrap()).unwrap();
    let want = b.attention_cached(&q, &kc, &vc, n_past + t).unwrap();

    assert_eq!(attended(Some(s)), bits(&want));
    assert_ne!(attended(Some(s)), attended(None), "the scale reaches the output");
}

#[test]
fn new_keeps_the_argument_order() {
    let d = LayerDims::new(4, 6, 2, 1, 2);
    assert_eq!((d.n_embd, d.n_ff, d.n_head, d.n_head_kv, d.head_dim), (4, 6, 2, 1, 2));
    assert_eq!((d.q_out(), d.kv_out()), (4, 2));
}

fn layer(i: usize) -> DenseWeights {
    DenseWeights::load(i, |name| {
        let shape = match name.trim_start_matches(&format!("blk.{i}.")) {
            "attn_q.weight" => vec![4, 4],
            "attn_k.weight" | "attn_v.weight" => vec![2, 4],
            "attn_output.weight" => vec![4, 4],
            "ffn_gate.weight" | "ffn_up.weight" => vec![6, 4],
            "ffn_down.weight" => vec![4, 6],
            _ => vec![4],
        };
        Ok(zeros_f32(shape))
    })
    .unwrap()
}

#[test]
fn load_names_every_weight_by_its_layer() {
    let mut names = Vec::new();
    DenseWeights::load(3, |name| {
        names.push(name.to_string());
        Ok(zeros_f32(vec![1]))
    })
    .unwrap();
    assert_eq!(names, [
        "blk.3.attn_norm.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "blk.3.attn_v.weight",
        "blk.3.attn_output.weight",
        "blk.3.ffn_norm.weight",
        "blk.3.ffn_gate.weight",
        "blk.3.ffn_up.weight",
        "blk.3.ffn_down.weight",
    ]);
}

#[test]
fn check_passes_the_right_shapes_and_names_the_wrong_one() {
    layer(0).check(&DIMS, 0).unwrap();
    let mut bad = layer(5);
    bad.wv = zeros_f32(vec![4, 4]);
    let err = bad.check(&DIMS, 5).unwrap_err().to_string();
    assert!(err.starts_with("blk.5.attn_v shape [4, 4]"), "{err}");
}

#[test]
fn the_qk_norms_must_be_head_dim_wide() {
    DIMS.check_qk_norm(&zeros_f32(vec![2]), &zeros_f32(vec![2]), 1).unwrap();
    let err = DIMS.check_qk_norm(&zeros_f32(vec![2]), &zeros_f32(vec![3]), 1).unwrap_err().to_string();
    assert_eq!(err, "blk.1.attn_k_norm last dim 3 != head_dim 2");
}
