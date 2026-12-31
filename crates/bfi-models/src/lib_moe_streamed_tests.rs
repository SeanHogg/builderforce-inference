//! The MoE families loaded tensor by tensor ([`crate::StreamLoader`]) against the file load, on
//! the toys of [`super::super::moe_fixtures`].

use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use bfi_gguf::writer::write_gguf;
use bfi_gguf::StreamedTensor;

use super::super::mla_fixtures::deepseek2;
use super::super::moe_fixtures::MoeToy;
use super::super::*;
use super::{bits, logits, TOKENS};
use crate::test_fixtures::streamed_whole;
use crate::{Session, StreamLoader};

fn toys() -> impl Iterator<Item = MoeToy> {
    let families: [fn() -> MoeToy; 3] = [MoeToy::qwen3moe, MoeToy::glm4moe, deepseek2];
    families.into_iter().flat_map(|toy| [toy(), toy().with_packed_experts()])
}

fn arriving(toy: &MoeToy) -> (StreamLoader, Vec<StreamedTensor>) {
    let (stream, tensors) = streamed_whole(&write_gguf(&toy.meta, &toy.tensors).unwrap());
    (StreamLoader::new_unlisted(Arc::new(CpuBackend), stream.header().unwrap()).unwrap(), tensors)
}

/// The logits after each of [`TOKENS`], one at a time.
fn steps(session: &mut Session) -> Vec<Vec<f32>> {
    TOKENS.iter().map(|&t| session.forward(&[t]).unwrap()).collect()
}

fn n_elems(toy: &MoeToy) -> u64 {
    toy.tensors.iter().map(|t| t.dims.iter().product::<u64>()).sum()
}

#[test]
fn a_streamed_model_gives_the_bits_of_the_file_load() {
    for toy in toys() {
        let name = toy.family.name;
        let want = bits(&logits(toy.load().unwrap().as_ref(), 1));
        let (mut loader, tensors) = arriving(&toy);
        tensors.into_iter().for_each(|t| loader.accept(t).unwrap());
        let mut session = loader.finish(8, DType::F32).unwrap();
        assert_eq!((session.architecture(), session.n_ctx(), session.params()), (name, 8, n_elems(&toy)));
        assert_eq!(bits(&steps(&mut session)), want, "{name}");
    }
}

#[test]
fn regression_a_stopped_pass_of_experts_in_memory_leaves_the_tokens_before_it() {
    // regression: only experts that are read from disk could be told to end a pass.
    for toy in toys() {
        let name = toy.family.name;
        let want = bits(&logits(toy.load().unwrap().as_ref(), 1));
        let (mut loader, tensors) = arriving(&toy);
        tensors.into_iter().for_each(|t| loader.accept(t).unwrap());
        let mut session = loader.finish(8, DType::F32).unwrap();
        let (before, pass) = TOKENS.split_at(2);
        session.prefill(before).unwrap();
        // Once before the first layer's experts are asked for, then before each: one has run.
        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        session.stop_when(Some(Arc::new(move || count.fetch_add(1, SeqCst) == 2)));
        let e = session.prefill(pass).unwrap_err();
        assert!(e.is::<PassStopped>(), "{name}: {e:#}");
        assert_eq!((calls.load(SeqCst), session.n_past()), (3, 2), "{name}");
        session.stop_when(None);
        assert_eq!(bits(&session.forward_each(pass).unwrap()), want[2..], "{name}");
    }
}

#[test]
fn a_stack_that_did_not_arrive_is_named() {
    let (mut loader, tensors) = arriving(&MoeToy::glm4moe());
    let but_one = tensors.into_iter().filter(|t| t.info.name != "blk.2.ffn_up_exps.weight");
    but_one.for_each(|t| loader.accept(t).unwrap());
    let err = loader.finish(8, DType::F32).err().expect("a stack is missing").to_string();
    assert_eq!(err, "missing tensor blk.2.ffn_up_exps.weight");
}

#[test]
fn a_block_that_is_not_run_is_not_wanted() {
    let (loader, tensors) = arriving(&MoeToy::glm4moe());
    let dropped: Vec<_> = tensors.iter().map(|t| t.info.name.as_str()).filter(|name| !loader.wants(name)).collect();
    assert_eq!(dropped, ["blk.3.nextn.eh_proj.weight", "blk.3.attn_output.bias", "blk.3.ffn_gate_exps.weight"]);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn a_streamed_model_whose_experts_stay_in_the_file_gives_the_same_bits() {
    for toy in toys() {
        let name = toy.family.name;
        let want = bits(&logits(toy.load().unwrap().as_ref(), 1));
        let (_dir, file) = toy.open();
        let sizes = ExpertSizes::of(file.header()).unwrap().unwrap();
        let (mut loader, tensors) = arriving(&toy);
        let stats = loader.page_experts(&file, sizes.min_budget).unwrap();
        let is_run = |name: &str| !name.starts_with("blk.3.");
        for t in tensors {
            let name = t.info.name.clone();
            assert_eq!(loader.wants(&name), is_run(&name) && !name.ends_with("_exps.weight"), "{name}");
            // One that is not wanted may be given all the same.
            loader.accept(t).unwrap();
        }
        let mut session = loader.finish(8, DType::F32).unwrap();
        assert_eq!((session.params(), stats.now().bytes_read), (n_elems(&toy), 0), "{name}");
        assert_eq!(bits(&steps(&mut session)), want, "{name}");
        let used = stats.now();
        assert!(used.bytes_read > 0 && used.peak_bytes <= sizes.min_budget, "{name}: {used:?}");
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn paging_refuses_a_budget_that_is_too_small_and_a_model_without_experts() {
    let toy = MoeToy::qwen3moe();
    let (_dir, file) = toy.open();
    let least = ExpertSizes::of(file.header()).unwrap().unwrap().min_budget;
    let err = arriving(&toy).0.page_experts(&file, least - 1).expect_err("too small").to_string();
    assert!(err.contains("bytes of memory for experts are too few"), "{err}");

    let bytes = crate::test_fixtures::bonsai_toy(true);
    let (stream, _) = streamed_whole(&bytes);
    let dense = bfi_gguf::GgufFile::from_bytes("toy.gguf", bytes).unwrap();
    let mut loader = StreamLoader::new_unlisted(Arc::new(CpuBackend), stream.header().unwrap()).unwrap();
    let err = loader.page_experts(&dense, u64::MAX).expect_err("no experts").to_string();
    assert_eq!(err, "architecture 'qwen3': expert paging needs a mixture-of-experts model");
}
