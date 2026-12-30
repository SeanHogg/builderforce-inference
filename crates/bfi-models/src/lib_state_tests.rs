//! A model's sequence state holds what each layer uses, and nothing for the other kind.

use super::hybrid_fixtures::Hybrid;
use super::*;

const TOKENS: [u32; 5] = [1, 2, 3, 0, 2];

fn models() -> [(Box<dyn Model>, usize); 2] {
    let (_dir, file) = open_bytes(&synthetic_qwen3_two_layer());
    let dense = load_model(&file, Arc::new(CpuBackend)).unwrap();
    let hybrid = Hybrid::quantized(TYPE_Q8_0).load(None).unwrap();
    let delta = hybrid.recurrent_layers().unwrap().iter().filter(|&&r| r).count();
    assert!(delta > 0 && delta < hybrid.n_layer(), "the hybrid has both kinds");
    [(dense, 0), (hybrid, delta)]
}

/// The logits' bits after each token of `tokens`, forwarded one by one.
fn decode(m: &dyn Model, state: &mut SeqState, tokens: &[u32]) -> Vec<Vec<u32>> {
    let step = |&t: &u32| {
        let logits = m.forward(&[t], &[state.n as i32], state).unwrap();
        logits.values.iter().map(|v| v.to_bits()).collect()
    };
    tokens.iter().map(step).collect()
}

#[test]
fn regression_a_state_holds_the_sum_of_its_layers_by_kind() {
    // regression: every layer of a hybrid model got both a K/V cache and a delta memory.
    for (model, delta) in models() {
        for kv_dtype in [DType::F32, DType::F16, DType::Q8_0] {
            let layout = StateLayout { kv_dtype, ..model.state_layout() };
            let state = SeqState::allocate_by_kind(&layout, model.recurrent_layers()).unwrap();
            let kv = 2 * layout.n_ctx * kv_cache::row_bytes(kv_dtype, layout.n_head_kv, layout.head_dim) as usize;
            let memory = 4 * layout.recurrent_shape.iter().product::<usize>();
            let want = (layout.n_layer - delta) * kv + delta * memory;
            // A snapshot of a full context copies every allocated byte.
            assert_eq!(state.snapshot_bytes(layout.n_ctx), want, "{} {kv_dtype:?}", model.architecture());
            let both = SeqState::allocate(&layout).snapshot_bytes(layout.n_ctx);
            assert_eq!(both - want, delta * kv + if delta > 0 { (layout.n_layer - delta) * memory } else { 0 });
        }
    }
}

#[test]
fn new_state_and_a_session_allocate_by_kind() {
    for (model, _) in models() {
        let n_ctx = model.n_ctx();
        let by_kind = SeqState::allocate_by_kind(&model.state_layout(), model.recurrent_layers()).unwrap().snapshot_bytes(n_ctx);
        assert_eq!(model.new_state(n_ctx).unwrap().snapshot_bytes(n_ctx), by_kind);
        assert_eq!(Session::try_new(model, 0).unwrap().state().snapshot_bytes(n_ctx), by_kind);
    }
}

#[test]
fn a_state_by_kind_decodes_snapshots_and_clears_to_the_same_bits() {
    for (model, delta) in models() {
        let m = model.as_ref();
        let whole = decode(m, &mut SeqState::allocate(&m.state_layout()), &TOKENS);
        let mut state = m.new_state(m.n_ctx()).unwrap();
        assert_eq!(state.is_rewindable(), delta == 0);
        assert_eq!(state.caps(), m.state_caps(), "as declared before it was allocated");
        assert_eq!(decode(m, &mut state, &TOKENS[..3]), whole[..3]);

        let copied = state.snapshot().unwrap();
        assert_eq!(copied.bytes(), state.snapshot_bytes(3));
        assert_eq!(decode(m, &mut state, &TOKENS[3..]), whole[3..], "the source goes on");
        assert_eq!(decode(m, &mut copied.restore(3).unwrap(), &TOKENS[3..]), whole[3..], "copied");
        let mut again = copied.restore(3).unwrap();
        assert_eq!(again.snapshot_bytes(3), copied.bytes(), "a restored state is no larger");
        again.rewind_or_clear(0);
        assert_eq!(decode(m, &mut again, &TOKENS), whole, "started over");
        let moved = copied.restore(3).unwrap().into_snapshot().unwrap();
        assert_eq!(decode(m, &mut moved.restore(3).unwrap(), &TOKENS[3..]), whole[3..], "moved");
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn regression_a_context_whose_state_cannot_be_allocated_is_an_error() {
    // regression: the allocation ended the process for a long context.
    for (model, _) in models() {
        // Over 2^50 bytes a tensor, which no system maps; past 64 bits.
        for (n_ctx, size) in [(1usize << 48, "bytes of sequence state"), (usize::MAX, "over 2^64 bytes")] {
            let err = model.new_state(n_ctx).err().expect("refused").to_string();
            assert!(err.contains(&format!("a context of {n_ctx} tokens")), "{err}");
            assert!(err.contains(size) && err.contains("use a smaller context"), "{err}");
        }
        assert!(model.new_state(4).is_ok(), "and the process goes on");
    }
}

#[test]
fn a_state_by_kind_rolls_back_to_a_checkpoint_and_decodes_the_same_bits() {
    for (model, delta) in models() {
        let m = model.as_ref();
        let mut state = m.new_state(m.n_ctx()).unwrap();
        let whole = decode(m, &mut state, &TOKENS);
        state.rewind_or_clear(0);
        decode(m, &mut state, &TOKENS[..2]);
        let from = state.checkpoint().unwrap();
        decode(m, &mut state, &[3, 3, 3]); // rejected, but for the first
        let kept = state.roll_back(from, 3).unwrap();
        assert_eq!(kept, if delta == 0 { 3 } else { 2 }, "a delta memory goes back to the checkpoint");
        state.rewind_or_clear(2);
        assert_eq!(state.n, 2);
        assert_eq!(decode(m, &mut state, &TOKENS[2..]), whole[2..], "{}", m.architecture());
    }
}

/// A model whose context is past what any system allocates.
#[cfg(target_pointer_width = "64")]
struct Endless;

#[cfg(target_pointer_width = "64")]
impl Model for Endless {
    fn architecture(&self) -> &'static str {
        "endless"
    }
    fn n_layer(&self) -> usize {
        1
    }
    fn n_embd(&self) -> usize {
        32
    }
    fn n_vocab(&self) -> usize {
        4
    }
    fn n_ctx(&self) -> usize {
        1 << 48
    }
    fn n_head(&self) -> usize {
        1
    }
    fn n_head_kv(&self) -> usize {
        1
    }
    fn head_dim(&self) -> usize {
        32
    }
    fn forward(&self, _: &[u32], _: &[i32], _: &mut SeqState) -> anyhow::Result<Logits> {
        anyhow::bail!("never reached")
    }
    fn state_layout(&self) -> StateLayout {
        let (n_ctx, kv_dtype) = (self.n_ctx(), DType::F32);
        StateLayout { n_layer: 1, n_ctx, n_head_kv: 1, head_dim: 32, kv_values: KvValues::Separate, n_recurrent: 0, recurrent_shape: [0; 3], kv_dtype }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn regression_a_session_does_not_need_the_memory_of_its_whole_context() {
    // regression: it was refused for a context that no request had asked for.
    let session = Session::try_new(Box::new(Endless), 0).unwrap();
    assert_eq!(session.n_ctx(), 1 << 48);
    assert_eq!(session.state().host().unwrap().k[0].shape, [kv_rows(0, 1 << 48), 1, 32]);
    let err = Endless.new_state(1 << 48).err().expect("refused").to_string();
    assert!(err.starts_with("a context of 281474976710656 tokens needs 72057594037927936 bytes"), "{err}");
}
