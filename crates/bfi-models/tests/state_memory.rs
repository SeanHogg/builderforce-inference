//! What a sequence and paged experts take in memory, and what happens when there is none left. A
//! process of its own, for the allocator that counts and refuses.

mod memory;
#[allow(dead_code)]
#[path = "../src/test_recording.rs"]
mod test_recording;
mod toys;

use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Barrier};

use bfi_core::{with_sequential, CpuBackend, NoMemory};
use bfi_gguf::GgufFile;
use bfi_models::{kv_cache, kv_rows, load_model, load_model_paged, ExpertSizes, Model, SeqState, Session};
use memory::Alone;
use test_recording::Recording;
use toys::{dense, experts, opened, ROW};

/// The context that long models are trained on.
const TRAINED: usize = 131_072;
/// The K and V tensors of the dense toy.
const TENSORS: usize = 4;
/// What is held beside the tensors: the lists they are in, an error's text.
const SLACK: usize = 16 << 10;

/// The bytes of `rows` rows of one of those tensors.
fn tensor(rows: usize) -> usize {
    rows * kv_cache::row_bytes(kv_cache::kv_dtype(), 1, ROW) as usize
}

fn model(bytes: Vec<u8>) -> Box<dyn Model> {
    load_model(&opened(bytes), Arc::new(CpuBackend)).unwrap()
}

/// `tokens` onto `state`: the logits' bits.
fn forward(model: &dyn Model, state: &mut SeqState, tokens: &[u32]) -> anyhow::Result<Vec<u32>> {
    let pos: Vec<i32> = (state.n..state.n + tokens.len()).map(|at| at as i32).collect();
    let logits = with_sequential(|| model.forward(tokens, &pos, state))?;
    Ok(logits.values.iter().map(|v| v.to_bits()).collect())
}

#[test]
fn regression_a_new_state_takes_the_memory_of_its_prompt_and_not_of_the_context() {
    // regression: the K/V of the whole context was allocated at once, 46 GiB for GLM 4.5 Air, and
    // Windows counts that whether it is written or not.
    let alone = Alone::wait();
    let model = model(dense(TRAINED));
    let prompt = 100;
    let (mut state, took) = alone.peak(|| model.start_state(prompt).unwrap());
    let most = TENSORS * tensor(kv_rows(prompt, TRAINED)) + SLACK;
    assert!(took <= most, "{took} bytes, at most {most} for {prompt} tokens");
    assert!(100 * most < TENSORS * tensor(TRAINED));

    forward(model.as_ref(), &mut state, &vec![0; prompt]).unwrap();
    assert_eq!(state.host().unwrap().k[0].shape[0], kv_rows(prompt, TRAINED), "the prompt found its room");

    let (session, took) = alone.peak(|| Session::try_new(model, 0).unwrap());
    assert!(took <= TENSORS * tensor(kv_rows(0, TRAINED)) + SLACK, "{took} bytes");
    assert_eq!(session.n_ctx(), TRAINED, "a conversation may still be as long");
}

#[test]
fn a_state_grows_by_one_tensor_after_another() {
    let alone = Alone::wait();
    let model = model(dense(TRAINED));
    let mut state = model.start_state(2000).unwrap();
    state.n = 2000;
    let (before, rows) = (alone.held(), [2000, 6000].map(|tokens| kv_rows(tokens, TRAINED)));
    let ((), took) = alone.peak(|| state.make_room(4000, TRAINED).unwrap());
    let more = TENSORS * (tensor(rows[1]) - tensor(rows[0]));
    assert!(took <= more + tensor(rows[0]) + SLACK, "{took} bytes: the old rows of one tensor beside {more} more");
    assert!(alone.held() - before <= more + SLACK, "the old ones are gone");
}

#[test]
fn regression_a_pass_without_memory_for_its_rows_is_an_error_and_the_state_goes_on() {
    // regression: the process ended.
    let alone = Alone::wait();
    let model = model(dense(TRAINED));
    // As many tokens as there are rows, so that the next one needs more.
    let mut source = model.start_state(100).unwrap();
    let full = kv_rows(100, TRAINED);
    forward(model.as_ref(), &mut source, &vec![0; full]).unwrap();
    let kept = source.snapshot().unwrap();
    let want = forward(model.as_ref(), &mut source, &[1]).unwrap();
    drop(source);

    let grown = kv_rows(full + 1, TRAINED);
    let more = tensor(grown) - tensor(full);
    for tensors in 0..TENSORS {
        let mut state = kept.restore(full).unwrap();
        // Enough to grow that many of them, and half of what the next one needs more.
        let left = tensors * more + tensor(grown) - more / 2;
        let refused = alone.with_only(left, || forward(model.as_ref(), &mut state, &[1])).unwrap_err();
        let what = format!("{} tokens need {} bytes of sequence state", full + 1, TENSORS * tensor(grown));
        assert!(refused.to_string().starts_with(&what), "{tensors} grown: {refused:#}");
        assert!(NoMemory::caused(&refused), "{refused:#}");
        assert_eq!(state.n, full, "{tensors} grown: no token more");
        assert_eq!(forward(model.as_ref(), &mut state, &[1]).unwrap(), want, "{tensors} grown: with memory again");
    }
}

/// The experts of the toy, from a file on disk.
fn on_disk() -> (tempfile::TempDir, GgufFile, ExpertSizes) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("experts.gguf");
    std::fs::write(&path, experts(8)).unwrap();
    let file = GgufFile::open(&path).unwrap();
    let sizes = ExpertSizes::of(file.header()).unwrap().expect("a model with experts");
    (dir, file, sizes)
}

/// The logits of one token on an empty sequence.
fn one(model: &dyn Model, state: &mut SeqState, token: u32) -> anyhow::Result<Vec<u32>> {
    assert!(state.rewind(0));
    forward(model, state, &[token])
}

#[test]
fn regression_an_expert_without_memory_takes_that_of_others_that_nobody_uses() {
    // regression: the process ended, or the request, with memory full of idle experts.
    let alone = Alone::wait();
    let (_dir, file, sizes) = on_disk();
    let resident = load_model(&file, Arc::new(CpuBackend)).unwrap();
    let mut state = resident.new_state(8).unwrap();
    let want = [0, 1].map(|token| one(resident.as_ref(), &mut state, token).unwrap());
    drop(resident);

    let (model, stats) = load_model_paged(&file, Arc::new(CpuBackend), 2 * sizes.total_bytes).unwrap();
    assert_eq!(one(model.as_ref(), &mut state, 0).unwrap(), want[0]);
    let before = stats.now();
    // Room for what one projection is read into, and not for the other expert.
    let got = alone.with_only(100 << 10, || one(model.as_ref(), &mut state, 1));
    assert_eq!(got.unwrap(), want[1]);
    let after = stats.now();
    assert!(after.budget_bytes < before.budget_bytes, "it does with less from here on: {after:?}");
    assert!(after.budget_bytes >= sizes.min_budget, "{after:?}");
    assert_eq!([0, 1].map(|token| one(model.as_ref(), &mut state, token).unwrap()), want);
}

#[test]
fn regression_an_expert_with_no_memory_at_all_is_an_error_and_the_model_goes_on() {
    // regression: the memory that placing it takes was not asked for in a way that can fail.
    let alone = Alone::wait();
    let (_dir, file, sizes) = on_disk();
    let (model, stats) = load_model_paged(&file, Arc::new(CpuBackend), 2 * sizes.total_bytes).unwrap();
    let mut state = model.new_state(8).unwrap();
    // Nothing is in memory that could go; with the second, it is read and cannot be placed or kept.
    for left in [0, 100 << 10] {
        let refused = alone.with_only(left, || one(model.as_ref(), &mut state, 0)).unwrap_err();
        let refused = format!("{refused:#}");
        assert!(refused.contains("_exps.weight, expert 0") && refused.contains("bytes could not be allocated"), "{refused}");
        assert_eq!(state.n, 0);
    }
    assert_eq!(stats.now().budget_bytes, 2 * sizes.total_bytes, "no expert went");
    one(model.as_ref(), &mut state, 0).unwrap();
}

#[test]
fn regression_an_expert_without_memory_takes_that_of_buffers_no_reader_uses() {
    // regression: a reader without a job kept its buffer, and the last one at a job gave up.
    let alone = Alone::wait();
    let (_dir, file, sizes) = on_disk();
    // The first two projections are placed once both readers have one, each in a buffer of its own.
    let (together, meet) = (Arc::new(AtomicUsize::new(0)), Barrier::new(2));
    let left = Arc::clone(&together);
    let backend = Recording::uploading_after(move || {
        if left.fetch_update(SeqCst, SeqCst, |n| n.checked_sub(1)).is_ok() {
            meet.wait();
        }
        Ok(())
    });
    let (model, stats) = load_model_paged(&file, Arc::new(backend), 2 * sizes.total_bytes).unwrap();
    assert_eq!(stats.now().times.readers, 2);
    let mut state = model.new_state(8).unwrap();
    together.store(2, SeqCst);
    // A buffer takes 76 KiB and a placed projection 68: room for the three of an expert with one
    // buffer (280), and not with two (356).
    let got = alone.with_only(320 << 10, || one(model.as_ref(), &mut state, 0)).unwrap();
    assert_eq!(together.load(SeqCst), 0, "both readers had a buffer");
    assert_eq!(one(model.as_ref(), &mut state, 0).unwrap(), got);
}

#[test]
fn regression_experts_that_come_and_go_take_no_new_memory() {
    // regression: each projection was read into a new buffer and placed in another, and both went
    // back to the system, which had to make their pages again for the next one.
    let alone = Alone::wait();
    let (_dir, file, sizes) = on_disk();
    // Room for one expert, of the four that these two tokens use in turn.
    let (model, stats) = load_model_paged(&file, Arc::new(CpuBackend), sizes.min_budget).unwrap();
    let mut state = model.new_state(8).unwrap();
    let mut both = || [0, 1].map(|token| one(model.as_ref(), &mut state, token).unwrap());
    let want = both();
    let before = stats.now();
    let (got, asked) = alone.large(|| [both(), both(), both()]);
    let used = stats.now().since(&before);
    assert_eq!((used.hits, used.bytes_read), (0, 6 * sizes.token_bytes), "each came from the file again: {used:?}");
    assert_eq!(got, [want.clone(), want.clone(), want]);
    // A projection takes 68 KiB, and what it is read into more.
    assert_eq!(asked, 0, "buffers of 64 KiB or more");
}
