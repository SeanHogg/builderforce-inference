//! A prompt whose second pass fails after its first is in the sequence. The model is a real toy
//! file, and what fails is a token that is not in its vocabulary.

use bfi_core::CpuBackend;
use bfi_gguf::ModelHeader;

use super::draft::{DraftModel, DraftTarget};
use super::*;
use crate::expert_memory::PLANNED_CONTEXT;
use crate::fit::header_fixture::moe_gguf;

/// [`moe_gguf`] with an answer that follows the whole prompt: every token has an embedding of its
/// own (61 does not divide a row of 32), the attention's output is a direction that the norm
/// after it keeps, and the experts, whose weights are all 1, add nothing that would hide it.
fn file() -> (tempfile::TempDir, std::path::PathBuf) {
    let mut bytes = moe_gguf();
    let header = ModelHeader::from_bytes(&bytes).unwrap();
    let mut fill = |name: &str, value: fn(usize) -> f32| {
        let tensor = header.tensors.iter().find(|t| t.name == name).unwrap();
        let at = (header.tensor_data_offset + tensor.offset) as usize;
        for (i, bytes) in bytes[at..at + tensor.n_elems() as usize * 4].chunks_exact_mut(4).enumerate() {
            bytes.copy_from_slice(&value(i).to_le_bytes());
        }
    };
    fill("token_embd.weight", |i| (i * 37 % 61) as f32 / 61.0 - 0.3);
    fill("blk.0.attn_output.weight", |i| ((i * 29 % 53) as f32 / 53.0 - 0.5) / 8.0);
    fill("blk.0.ffn_down_exps.weight", |_| 0.0);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("moe.gguf");
    std::fs::write(&path, bytes).unwrap();
    (dir, path)
}

/// `start`, a whole pass of tokens, and one that the model does not have.
fn failing(start: &[u32]) -> Vec<u32> {
    let pass = (0..PLANNED_CONTEXT as u32).map(|at| at % 8);
    start.iter().copied().chain(pass).chain([99]).collect()
}

#[test]
fn regression_a_draft_follows_its_target_again_after_a_pass_that_failed() {
    // regression: the first pass stayed in the draft's sequence, and the next prompt went after it.
    let (_dir, path) = file();
    let tokenizer = Tokenizer::from_header(&ModelHeader::open(&path).unwrap()).unwrap();
    // Room for the pass and four tokens more.
    let n_ctx = PLANNED_CONTEXT + 4;
    let load = || DraftModel::load(&path, 4, DraftTarget { tokenizer: &tokenizer, n_vocab: 8, n_ctx }, Arc::new(CpuBackend)).unwrap();
    let prompt = [1, 2, 3, 0, 5, 6];
    let mut fresh = load();
    let want = fresh.propose(&prompt, 2).unwrap();

    let mut draft = load();
    // First with nothing held, then with a start that the failed prompt shares.
    for start in [&prompt[..0], &prompt[..4]] {
        assert!(draft.propose(&failing(start), 2).is_err());
        assert_eq!(draft.held(), start);
        assert_eq!(draft.propose(&prompt, 2).unwrap(), want, "after {} held tokens", start.len());
        assert_eq!(draft.held()[..prompt.len()], prompt);
        assert_eq!(draft.logits(), fresh.logits(), "rows of the failed pass would change them");
    }
}

#[test]
fn regression_a_draft_does_not_propose_from_the_logits_of_a_longer_sequence() {
    // regression: after a pass that failed, a prompt of exactly the tokens still held fed nothing,
    // and the logits were those of the sequence before. So did one a token shorter, once the last
    // held token was dropped for that.
    let (_dir, path) = file();
    let tokenizer = Tokenizer::from_header(&ModelHeader::open(&path).unwrap()).unwrap();
    let target = || DraftTarget { tokenizer: &tokenizer, n_vocab: 8, n_ctx: PLANNED_CONTEXT + 4 };
    let load = || DraftModel::load(&path, 4, target(), Arc::new(CpuBackend)).unwrap();
    let (longer, shared) = ([1, 2, 3, 0, 5, 6], [1, 2, 3, 0]);
    for next in [&shared[..], &shared[..3]] {
        let mut fresh = load();
        fresh.propose(next, 1).unwrap();

        let mut draft = load();
        draft.propose(&longer, 1).unwrap();
        assert_ne!(draft.logits(), fresh.logits(), "the two prompts have answers of their own");
        assert!(draft.propose(&failing(&shared), 1).is_err());
        draft.propose(next, 1).unwrap();
        assert_eq!((draft.held(), draft.logits()), (next, fresh.logits()));
    }
}

#[test]
fn a_prompt_that_fails_between_passes_leaves_what_the_target_kept() {
    let (_dir, path) = file();
    let params = SampleParams::default();
    let (kept, next) = ([1, 2, 3], vec![1, 2, 3, 0, 5]);
    let logits = |engine: &mut Engine, ids: Vec<u32>| {
        let slot = engine.prefill_ids(ids, &params, true).unwrap();
        assert_eq!(slot.state.n, slot.prompt_len);
        slot.logits.values.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
    };
    let want = logits(&mut Engine::load(&path).unwrap(), next.clone());

    let mut engine = Engine::load(&path).unwrap();
    logits(&mut engine, kept.to_vec());
    assert!(engine.prefill_ids(failing(&kept), &params, true).is_err());
    let before = engine.forwarded_tokens();
    assert_eq!(logits(&mut engine, next), want);
    assert_eq!(engine.forwarded_tokens() - before, 2, "the first three came from the cache");
}
