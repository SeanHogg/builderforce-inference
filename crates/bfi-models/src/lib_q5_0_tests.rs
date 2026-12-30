//! Q5_0 tensors, which are Q8_0 ones of the same values once they are placed: against the same
//! model written as Q8_0, through each loader, and what the two take in the file and in memory.

use bfi_gguf::writer::TensorWrite;
use bfi_gguf::{lookup_type, synthetic_blocks, GgmlType, StreamedTensor, TYPE_Q5_0};

use super::moe_fixtures::MoeToy;
use super::moe_tests::{bits, logits, TOKENS};
use super::*;
use crate::rope_scaling::tests::gguf;
use crate::test_fixtures::{streamed_whole, toy_q_adapter, typed_toy};

fn q5_0() -> &'static GgmlType {
    lookup_type(TYPE_Q5_0).unwrap()
}

/// Q5_0 blocks rewritten as Q8_0.
fn converted(blocks: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; blocks.len() / 22 * 34];
    q5_0().convert_held(blocks, &mut out).unwrap();
    out
}

/// `toy` with every matrix in Q5_0, of made-up values, and the same model in Q8_0.
fn in_both(toy: fn() -> MoeToy) -> [MoeToy; 2] {
    let (mut five, mut eight) = (toy(), toy());
    let matrices = |toy: &MoeToy| -> Vec<usize> { (0..toy.tensors.len()).filter(|&i| toy.tensors[i].dims.len() > 1).collect() };
    for i in matrices(&five) {
        let blocks = five.tensors[i].dims.iter().product::<u64>() as usize / 32;
        let data = synthetic_blocks(TYPE_Q5_0, blocks, i as u32).unwrap();
        (eight.tensors[i].ty, eight.tensors[i].data) = (lookup_type(TYPE_Q8_0).unwrap(), converted(&data));
        (five.tensors[i].ty, five.tensors[i].data) = (q5_0(), data);
    }
    [five, eight]
}

#[test]
fn regression_a_q5_0_model_gives_the_bits_of_the_same_model_in_q8_0() {
    // regression: "unknown GGML type id 6", which every Q4_K_M of V2 Lite and GLM 4.5 Air met.
    for toy in [MoeToy::qwen3moe, MoeToy::glm4moe] {
        let [five, eight] = in_both(toy).map(|toy| bits(&logits(toy.load().unwrap().as_ref(), TOKENS.len())));
        assert_eq!(five, eight);
    }
}

#[test]
fn a_streamed_q5_0_model_gives_the_bits_of_the_same_model_in_q8_0() {
    let run = |change: fn(StreamedTensor) -> StreamedTensor| {
        let (stream, tensors) = streamed_whole(&typed_toy(q5_0()));
        let mut loader = StreamLoader::new(Arc::new(CpuBackend), stream.header().unwrap()).unwrap();
        for t in tensors {
            loader.accept(change(t)).unwrap();
        }
        let logits = loader.finish(8, DType::F32).unwrap().forward(&[1, 5, 3]).unwrap();
        logits.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let as_q8_0 = |mut t: StreamedTensor| {
        if t.info.ggml_type == TYPE_Q5_0 {
            (t.info.ggml_type, t.bytes) = (TYPE_Q8_0, converted(&t.bytes));
        }
        t
    };
    assert_eq!(run(|t| t), run(as_q8_0));
}

#[test]
fn the_plan_counts_what_the_weights_take_in_memory_and_the_file_what_it_has() {
    let [five, eight] = in_both(MoeToy::qwen3moe).map(|toy| toy.open());
    let [(file, memory), (file_q8, memory_q8)] =
        [&five.1, &eight.1].map(|f| (f.header().weight_bytes().unwrap(), weight_memory(f.header()).unwrap()));
    assert_eq!((memory, memory_q8), (file_q8, file_q8));
    assert!(file < memory, "{file} bytes in the file, {memory} in memory");

    let [five, eight] = [&five.1, &eight.1].map(|f| ExpertSizes::of(f.header()).unwrap().unwrap());
    assert_eq!((five.memory_bytes, eight.memory_bytes), (eight.total_bytes, eight.total_bytes));
    assert_eq!((five.total_bytes * 34, five.token_bytes * 34), (eight.total_bytes * 22, eight.token_bytes * 22));
    // Experts are as large in the cache. Each projection has 64 blocks: in both types they are read
    // into as many whole blocks of the file, and Q5_0 is converted in a buffer beside that.
    let rooms = [22, 34].map(|block| bfi_gguf::read_room(64 * block));
    assert_eq!(five.min_budget - rooms[0], eight.min_budget - rooms[1] + 64 * 34);
}

#[test]
fn an_adapter_is_counted_over_the_bytes_its_target_takes_in_memory() {
    let data = synthetic_blocks(TYPE_Q5_0, 128 * 4, 1).unwrap();
    let target = TensorWrite { name: "blk.0.attn_q.weight".into(), dims: vec![128, 128], ty: q5_0(), data };
    let file = gguf("qwen3", &[], &[target]);
    let extra = toy_q_adapter(128).extra_bytes(file.header());
    assert_eq!(weight_memory(file.header()).unwrap() + extra, 128 * 128 * 4);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn paged_q5_0_experts_give_the_same_bits_and_are_read_at_the_files_size() {
    let [five, _] = in_both(MoeToy::glm4moe);
    let want = bits(&logits(five.load().unwrap().as_ref(), TOKENS.len()));
    let (_dir, file) = five.open();
    let sizes = ExpertSizes::of(file.header()).unwrap().unwrap();
    for budget in [sizes.min_budget, 2 * sizes.memory_bytes] {
        let (model, experts) = load_model_paged(&file, Arc::new(CpuBackend), budget).unwrap();
        for chunk in [TOKENS.len(), 1] {
            assert_eq!(bits(&logits(model.as_ref(), chunk)), want, "{budget} bytes, {chunk} tokens at once");
        }
        let used = experts.now();
        assert!(used.peak_bytes <= budget, "{used:?}");
        // One expert: three projections of 64 blocks.
        assert_eq!(used.bytes_read, (used.asked - used.hits) * 3 * 64 * 22, "{used:?}");
    }
}
