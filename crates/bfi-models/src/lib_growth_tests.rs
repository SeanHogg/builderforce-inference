//! A sequence whose K/V gets its rows as it needs them: the bits are those of one that had all of
//! them from the start, for every kind of attention and every type of cache.

use super::hybrid_fixtures::Hybrid;
use super::mla_fixtures::deepseek2;
use super::moe_fixtures::MoeToy;
use super::*;

/// The context of every model here, more than two growths long.
const N_CTX: usize = 640;
/// The tokens of a prompt pass. A state grows from 1 row to 326, 606 and [`N_CTX`].
const PASS: usize = 70;

/// A dense model, two families with experts, one with latent attention, and one with recurrent
/// layers.
fn models() -> Vec<Box<dyn Model>> {
    let ctx = || MetaValue::U32(N_CTX as u32);
    let dense = bfi_gguf::GgufFile::from_bytes("toy.gguf", crate::test_fixtures::bonsai_toy_f32_of(N_CTX as u32)).unwrap();
    let mut models = vec![load_model(&dense, Arc::new(CpuBackend)).unwrap()];
    for mut toy in [MoeToy::qwen3moe(), MoeToy::glm4moe(), deepseek2()] {
        toy.set("context_length", ctx());
        models.push(toy.load().unwrap());
    }
    let mut hybrid = Hybrid::plain(false);
    hybrid.meta.insert("qwen35.context_length".into(), ctx());
    models.push(hybrid.load(None).unwrap());
    models
}

/// A state of `model` with room for `rows` tokens, its cache in `kv_dtype`.
fn state(model: &dyn Model, rows: usize, kv_dtype: DType) -> SeqState {
    SeqState::allocate_by_kind(&StateLayout { n_ctx: rows, kv_dtype, ..model.state_layout() }, model.recurrent_layers()).unwrap()
}

/// The logits' bits after each pass of `lengths` tokens onto `state`.
fn passes(model: &dyn Model, state: &mut SeqState, lengths: &[usize]) -> Vec<Vec<u32>> {
    let step = |&n: &usize| {
        let at = state.n..state.n + n;
        // A token that depends on its place, of the smallest vocabulary here.
        let tokens: Vec<u32> = at.clone().map(|i| (i * 7 % 11) as u32).collect();
        let pos: Vec<i32> = at.map(|i| i as i32).collect();
        let logits = model.forward(&tokens, &pos, state).unwrap();
        logits.values.iter().map(|v| v.to_bits()).collect()
    };
    lengths.iter().map(step).collect()
}

/// The rows each layer's keys have.
fn rows(state: &SeqState) -> Vec<usize> {
    state.host().unwrap().k.iter().map(|k| k.shape[0]).collect()
}

/// The rows a state of `model` has when each layer with K/V has `n`.
fn each(model: &dyn Model, n: usize) -> Vec<usize> {
    let recurrent = |layer: usize| model.recurrent_layers().is_some_and(|kinds| kinds[layer]);
    (0..model.n_layer()).map(|layer| if recurrent(layer) { 0 } else { n }).collect()
}

const CACHES: [DType; 3] = [DType::F32, DType::F16, DType::Q8_0];

#[test]
fn a_state_that_grows_gives_the_bits_of_one_that_had_all_its_rows() {
    // A prompt in passes, then token by token to the last of the context.
    let mut lengths = vec![PASS; N_CTX / PASS];
    lengths.resize(lengths.len() + N_CTX % PASS, 1);
    for model in models() {
        let model = model.as_ref();
        for kv_dtype in CACHES {
            let what = format!("{} {kv_dtype:?}", model.architecture());
            let want = passes(model, &mut state(model, N_CTX, kv_dtype), &lengths);
            let mut grown = state(model, 1, kv_dtype);
            let mut had = vec![rows(&grown)];
            for (n, want) in lengths.iter().zip(&want) {
                assert_eq!(&passes(model, &mut grown, &[*n])[0], want, "{what} at {}", grown.n);
                if had.last() != Some(&rows(&grown)) {
                    had.push(rows(&grown));
                }
            }
            assert_eq!(had, [1, 326, 606, N_CTX].map(|n| each(model, n)), "{what}");
        }
    }
}

#[test]
fn a_cached_prefix_goes_on_from_a_small_state_with_the_same_bits() {
    let lengths = [PASS; 6];
    for model in models() {
        let model = model.as_ref();
        for kv_dtype in CACHES {
            let what = format!("{} {kv_dtype:?}", model.architecture());
            let mut source = state(model, N_CTX, kv_dtype);
            passes(model, &mut source, &lengths[..1]);
            let kept = source.snapshot().unwrap();
            let want = passes(model, &mut source, &lengths[1..]);

            let mut restored = kept.restore(PASS).unwrap();
            assert_eq!(rows(&restored), each(model, 326), "{what}: room for its tokens");
            assert_eq!(passes(model, &mut restored, &lengths[1..]), want, "{what}");
            assert_eq!(rows(&restored), each(model, 606), "{what}: it had to grow");
        }
    }
}

#[test]
fn a_sequence_ends_at_the_models_context_whatever_rows_it_has() {
    for model in models() {
        let mut state = model.start_state(PASS).unwrap();
        passes(model.as_ref(), &mut state, &[PASS; 9]);
        let left = N_CTX - state.n;
        let too_many: Vec<i32> = (0..=left).map(|i| (state.n + i) as i32).collect();
        let refused = model.forward(&vec![1; left + 1], &too_many, &mut state).unwrap_err().to_string();
        assert_eq!(refused, format!("forward: KV overflow n={} + t={} > n_ctx={N_CTX}", state.n, left + 1));
        passes(model.as_ref(), &mut state, &[left]);

        let mut session = Session::try_new(model, 0).unwrap();
        assert_eq!(session.n_ctx(), N_CTX);
        session.set_state(state);
        let refused = session.forward(&[1]).unwrap_err().to_string();
        assert_eq!(refused, format!("{}: {N_CTX} cached + 1 new tokens > {N_CTX} context", crate::CONTEXT_EXCEEDED));
    }
}

#[test]
fn regression_a_session_starts_with_room_for_a_few_tokens() {
    // regression: it had the K/V of its whole context from the start.
    for model in models() {
        let want = each(model.as_ref(), kv_rows(0, N_CTX));
        assert_eq!(rows(Session::try_new(model, 0).unwrap().state()), want);
    }
}
