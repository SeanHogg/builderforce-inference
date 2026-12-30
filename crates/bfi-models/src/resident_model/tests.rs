//! The GPU model behind [`Model`] against the resident model it wraps (skipped without a GPU).

use bfi_core::resident::open_native;
use bfi_gguf::{lookup_type, GgufFile, TYPE_BF16};

use super::*;
use crate::state::{Rewind, Snapshot};
use crate::test_fixtures::{bonsai_toy, typed_toy};

const PROMPT: [u32; 5] = [1, 5, 9, 3, 14];

fn toy() -> Option<ResidentModel> {
    bfi_core::gpu_or_skip(open_native(), "the GPU model tests")?;
    let file = GgufFile::from_bytes("toy.gguf", bonsai_toy(false)).unwrap();
    Some(load_resident_model(&file, None).unwrap())
}

fn feed(model: &ResidentModel, state: &mut SeqState, tokens: &[u32]) -> Vec<f32> {
    let pos: Vec<i32> = (state.n as i32..).take(tokens.len()).collect();
    model.forward(tokens, &pos, state).unwrap().values
}

#[test]
fn it_gives_the_resident_models_logits_and_rewinds_in_place() {
    let Some(model) = toy() else { return };
    let mut state = model.new_state(model.n_ctx()).unwrap();
    assert_eq!((state.caps().rewind, state.caps().snapshot), (Rewind::InPlace, Snapshot::Device));
    assert_eq!(state.caps(), model.state_caps());
    let prompt = feed(&model, &mut state, &PROMPT);
    let step = feed(&model, &mut state, &[7]);

    let direct = model.core.with(|m| {
        m.rewind(0);
        [&PROMPT[..], &[7]].map(|tokens| block_on(m.logits(tokens)).unwrap())
    });
    assert_eq!([prompt, step.clone()], direct);

    assert!(state.rewind(PROMPT.len()));
    feed(&model, &mut state, &[2, 11]);
    assert!(state.rewind(PROMPT.len()));
    assert_eq!(feed(&model, &mut state, &[7]), step, "the rows past the rewind were overwritten");
}

#[test]
fn the_one_sequence_is_refused_while_it_is_out_and_comes_back_empty() {
    let Some(model) = toy() else { return };
    let mut state = model.new_state(8).unwrap();
    let first = feed(&model, &mut state, &PROMPT);
    let busy = model.new_state(8).err().expect("the sequence is out");
    assert!(busy.downcast_ref::<SlotBusy>().is_some(), "{busy:#}");
    // As a request that is aborted, or panics, ends.
    drop(state);
    let mut again = model.new_state(8).unwrap();
    assert_eq!(again.n, 0);
    assert_eq!(feed(&model, &mut again, &PROMPT), first);
    let e = model.new_state(model.n_ctx() + 1).err().unwrap().to_string();
    assert!(e.contains("does not fit"), "{e}");
}

#[test]
fn a_kept_sequence_is_restored_whole_or_in_part_into_the_slot() {
    let Some(model) = toy() else { return };
    let mut state = model.new_state(8).unwrap();
    feed(&model, &mut state, &PROMPT);
    let next = feed(&model, &mut state, &[7]);
    let (n, bytes) = (state.n, state.snapshot_bytes(state.n));
    let rows = state.into_snapshot().expect("read back");
    assert!(rows.bytes() == bytes && bytes > 0);

    // Another sequence uses the slot, then gives it back.
    let mut other = model.new_state(8).unwrap();
    feed(&model, &mut other, &[2, 2, 2]);
    assert!(rows.restore(n).is_err(), "the slot is in use");
    drop(other);

    let mut part = rows.restore(PROMPT.len()).unwrap();
    assert_eq!(part.n, PROMPT.len());
    assert_eq!(feed(&model, &mut part, &[7]), next);
    drop(part);
    assert_eq!(rows.restore(n).unwrap().n, n);
    assert!(rows.restore(model.n_ctx() + 1).is_err());
    model.new_state(8).expect("a failed restore gives the slot back");
}

#[test]
fn a_state_of_another_model_or_out_of_order_is_an_error() {
    let Some(model) = toy() else { return };
    let mut host = SeqState::allocate(&model.state_layout());
    assert!(model.forward(&[1], &[0], &mut host).unwrap_err().to_string().contains("not this GPU model's"));
    let other = toy().unwrap();
    let mut theirs = other.new_state(8).unwrap();
    assert!(model.forward(&[1], &[0], &mut theirs).is_err());
    let mut state = model.new_state(8).unwrap();
    assert!(model.forward(&[1], &[3], &mut state).is_err(), "a gap");
    let over = model.forward(&[1; 33], &(0..33).collect::<Vec<i32>>(), &mut state).unwrap_err().to_string();
    assert!(over.starts_with(crate::CONTEXT_EXCEEDED), "{over}");
    assert_eq!(state.n, 0);
    feed(&model, &mut state, &PROMPT);
}

#[test]
fn it_says_what_it_cannot_do() {
    let Some(model) = toy() else { return };
    assert_eq!((model.max_states(), model.batched_verify(), model.embeds()), (1, false, false));
    let mut state = model.new_state(8).unwrap();
    let e = model.embed_last(&[1], &[0], &mut state).unwrap_err().to_string();
    assert!(e.contains("embeddings need the CPU"), "{e}");
}

#[test]
fn regression_what_failed_work_reserved_is_given_back_and_counted_in_the_peak() {
    // regression: it was given back unseen, so a request that ran out of memory reported a
    // peak from before that.
    let Some(model) = toy() else { return };
    model.core.with(|m| {
        let gpu = m.gpu().clone();
        gpu.release_unused();
        let before = gpu.memory().expect("sampled by the load").reserved_bytes;
        gpu.reset_peak_memory();
        drop(gpu.empty_f32(16 << 20));
        m.discard_failed_work();
        let after = gpu.memory().unwrap();
        assert!(after.peak_reserved_bytes >= before + (64 << 20), "{after:?}, {before} before");
        assert!(after.reserved_bytes <= before, "{after:?}, {before} before");
    });
}

#[test]
fn a_request_is_metered_from_another_thread() {
    let Some(model) = toy() else { return };
    std::thread::scope(|s| {
        s.spawn(|| {
            let request = model.meter().start();
            let mut state = model.new_state(8).unwrap();
            feed(&model, &mut state, &PROMPT);
            let (busy, peak) = request.finish();
            // `None` where the adapter has no timestamp queries.
            assert!(busy.is_none_or(|t| !t.is_zero()));
            assert!(peak.is_some_and(|bytes| bytes > 0));
        });
    });
}

#[test]
fn regression_a_file_the_gpu_cannot_run_is_refused_by_its_header() {
    // No GPU needed: the header is checked before one is opened.
    let refused = |bytes| load_resident_model(&GgufFile::from_bytes("toy.gguf", bytes).unwrap(), None).err().unwrap();
    assert!(!crate::streamed_weight_types(crate::StreamBackend::WebGpu).contains(&"BF16"));
    let e = refused(typed_toy(lookup_type(TYPE_BF16).unwrap()));
    assert!(e.to_string().starts_with("unsupported_type: ") && e.to_string().contains("BF16"), "{e:#}");

    let meta = [("general.architecture".to_string(), bfi_gguf::MetaValue::String("llama".into()))].into();
    let e = refused(bfi_gguf::writer::write_gguf(&meta, &[]).unwrap()).to_string();
    assert!(e.contains("llama") && e.contains("qwen3"), "{e}");
}
