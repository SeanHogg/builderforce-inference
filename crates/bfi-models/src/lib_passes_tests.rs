//! One input in passes of every length: the bits are those of one pass.

use super::hybrid_fixtures::Hybrid;
use super::moe_fixtures::MoeToy;
use super::moe_tests::TOKENS;
use super::*;

/// The lengths to cut 7 tokens by, one pass for all of them last.
const LENGTHS: [usize; 6] = [1, 2, 3, 4, 6, 7];

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The last logits of [`TOKENS`], and of one more token, when the first `held` are in the
/// sequence already and the others come in passes of `most`; and what each pass was said to be.
fn computed(model: &dyn Model, held: usize, most: usize) -> ([Vec<u32>; 2], Vec<(usize, usize)>) {
    let mut state = model.new_state(model.n_ctx()).unwrap();
    if held > 0 {
        let pos: Vec<i32> = (0..held as i32).collect();
        model.forward(&TOKENS[..held], &pos, &mut state).unwrap();
    }
    let mut passes = Vec::new();
    let last = in_passes(
        model,
        &TOKENS[held..],
        &mut state,
        most,
        |kept, pass| passes.push((kept, pass)),
        |tokens, pos, state| model.forward(tokens, pos, state),
    );
    let last = last.unwrap();
    assert_eq!(state.n, TOKENS.len());
    let next = model.forward(&[5], &[TOKENS.len() as i32], &mut state).unwrap();
    ([bits(&last.values), bits(&next.values)], passes)
}

fn assert_no_cut_shows(model: &dyn Model, what: &str) {
    let (want, _) = computed(model, 0, TOKENS.len());
    for held in [0, 3] {
        for most in LENGTHS {
            let (got, passes) = computed(model, held, most);
            assert_eq!(got, want, "{what}: {held} held, passes of {most}");
            assert!(passes.iter().all(|&(_, pass)| (1..=most).contains(&pass)), "{what}: {passes:?}");
            assert_eq!(passes.len(), (TOKENS.len() - held).div_ceil(most), "{what}: {passes:?}");
            let mut kept = held;
            for (said, pass) in passes {
                kept += pass;
                assert_eq!(said, kept, "{what}: every token once, in order");
            }
        }
    }
}

#[test]
fn a_prompts_bits_do_not_depend_on_its_passes() {
    for (what, toy) in [("qwen3moe", MoeToy::qwen3moe()), ("glm4moe", MoeToy::glm4moe().with_packed_experts())] {
        assert_no_cut_shows(toy.load().unwrap().as_ref(), what);
    }
}

#[test]
fn a_hybrids_recurrent_state_goes_from_pass_to_pass() {
    for (what, toy) in [("f32", Hybrid::plain(false)), ("Q8_0", Hybrid::quantized(TYPE_Q8_0))] {
        let model = toy.load(None).unwrap();
        assert!(model.state_layout().n_recurrent > 0);
        assert_no_cut_shows(model.as_ref(), what);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_paged_model_gives_the_same_and_asks_for_an_expert_once_a_pass() {
    let toy = MoeToy::qwen3moe().with_packed_experts();
    let (want, _) = computed(toy.load().unwrap().as_ref(), 0, TOKENS.len());
    let (_dir, file) = toy.open();
    let sizes = ExpertSizes::of(file.header()).unwrap().expect("a model with experts");
    let (model, experts) = load_model_paged(&file, Arc::new(CpuBackend), sizes.min_budget).unwrap();
    assert_no_cut_shows(model.as_ref(), "paged");
    let before = experts.now().asked;
    let (got, passes) = computed(model.as_ref(), 0, 3);
    assert_eq!(got, want, "as the one in memory");
    // The three passes of the prompt, and the token after it.
    let most = (passes.len() + 1) * toy.n_layer * super::moe_fixtures::N_EXPERT;
    assert!(experts.now().asked - before <= most as u64);
}

#[test]
fn an_embeddings_bits_do_not_depend_on_its_passes() {
    let file = bfi_gguf::GgufFile::from_bytes("toy.gguf", crate::test_fixtures::bonsai_toy_f32(true)).unwrap();
    let model = load_model(&file, Arc::new(CpuBackend)).unwrap();
    let mut state = model.new_state(TOKENS.len()).unwrap();
    let want = bits(&embed_ids(model.as_ref(), &TOKENS, &mut state).unwrap());
    for most in LENGTHS {
        let mut passes = Vec::new();
        // The state is the last round's: it is emptied first.
        let got = embed_in_passes(model.as_ref(), &TOKENS, &mut state, most, |kept, pass| passes.push((kept, pass))).unwrap();
        assert_eq!(bits(&got), want, "passes of {most}");
        assert_eq!((passes.len(), passes.last().unwrap().0), (TOKENS.len().div_ceil(most), TOKENS.len()));
    }
    assert!(embed_in_passes(model.as_ref(), &[], &mut state, 2, |_, _| ()).is_err());
}

#[test]
fn a_model_without_an_embedding_pass_refuses_before_it_computes() {
    let model = MoeToy::qwen3moe().load().unwrap();
    assert!(!model.embeds());
    let mut state = model.new_state(TOKENS.len()).unwrap();
    assert!(embed_in_passes(model.as_ref(), &TOKENS, &mut state, 2, |_, _| ()).is_err());
    assert_eq!(state.n, 0);
}
