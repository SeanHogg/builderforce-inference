//! Paged experts stay in the file's rows and experts in memory go into groups wherever this CPU
//! can read them so: the two answer with the same bits. A process of its own, for
//! `BFI_WEIGHT_LAYOUT`, which is read once.

// This model of the toys is all that is used here.
#[allow(dead_code)]
mod toys;

use std::sync::Arc;

use bfi_core::{Backend, CpuBackend, DType, Storage};
use bfi_gguf::writer::TensorWrite;
use bfi_gguf::{f32_to_f16, le_bytes_of, lookup_type, synthetic_blocks, synthetic_floats, GgufFile};
use bfi_gguf::{TYPE_F16, TYPE_F32, TYPE_Q4_0, TYPE_Q4_K, TYPE_Q5_0, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};
use bfi_models::{load_model, load_model_paged, ExpertSizes, Model};
use toys::{experts_of, ROW};

/// A prompt so long that the rows of one expert are repacked for it on every CPU: 70 of these
/// tokens go to one expert of the first layer, and 10 to the other.
const N_TOKENS: usize = 80;

/// Made-up weights of type `ty`.
fn made_up(ty: u32, name: &str, dims: &[usize]) -> TensorWrite {
    let (n, seed) = (dims.iter().product::<usize>(), name.bytes().map(u32::from).sum());
    let kind = lookup_type(ty).unwrap();
    let data = match ty {
        TYPE_F32 => le_bytes_of(&synthetic_floats(n, seed)),
        TYPE_F16 => synthetic_floats(n, seed).into_iter().flat_map(|v| f32_to_f16(v).to_le_bytes()).collect(),
        _ => synthetic_blocks(ty, n / kind.block_elems, seed).unwrap(),
    };
    TensorWrite { name: name.into(), dims: dims.iter().map(|&d| d as u64).collect(), ty: kind, data }
}

/// The bits of every token's logits, `chunk` tokens at a time.
fn answers(model: &dyn Model, chunk: usize) -> Vec<u32> {
    let tokens: Vec<u32> = (0..N_TOKENS).map(|i| u32::from(i % 8 == 7)).collect();
    let mut state = model.new_state(N_TOKENS).unwrap();
    let mut bits = Vec::new();
    for tokens in tokens.chunks(chunk) {
        let pos: Vec<i32> = (0..tokens.len()).map(|i| (state.n + i) as i32).collect();
        for logits in model.forward_each(tokens, &pos, &mut state).unwrap() {
            assert!(logits.values.iter().all(|v| v.is_finite()));
            bits.extend(logits.values.iter().map(|v| v.to_bits()));
        }
    }
    bits
}

#[test]
fn paged_experts_in_rows_give_the_bits_of_resident_ones_in_groups() {
    std::env::set_var("BFI_WEIGHT_LAYOUT", "groups");
    let mut in_groups = 0;
    for ty in [TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0, TYPE_Q5_0, TYPE_Q4_0, TYPE_F16, TYPE_F32] {
        let what = lookup_type(ty).unwrap().name;
        if let Some(dtype) = DType::from_ggml(ty).filter(|&dtype| dtype != DType::F32) {
            let one = made_up(ty, "one", &[ROW, ROW]);
            let placed = CpuBackend.upload_quant(&[ROW, ROW], dtype, &one.data).unwrap();
            in_groups += usize::from(matches!(placed.storage, Storage::Interleaved(_)));
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("experts.gguf");
        std::fs::write(&path, experts_of(N_TOKENS, |name, dims| made_up(ty, name, dims))).unwrap();
        let file = GgufFile::open(&path).unwrap();
        let sizes = ExpertSizes::of(file.header()).unwrap().expect("a model with experts");
        let resident = load_model(&file, Arc::new(CpuBackend)).unwrap();
        // One token, a few, and all at once.
        let chunks = [1, 5, N_TOKENS];
        let want = chunks.map(|chunk| answers(resident.as_ref(), chunk));
        // Experts that come and go in each other's memory, and experts that stay.
        for budget in [sizes.min_budget, 2 * sizes.memory_bytes] {
            let (paged, stats) = load_model_paged(&file, Arc::new(CpuBackend), budget).unwrap();
            for (chunk, want) in chunks.iter().zip(&want) {
                assert!(answers(paged.as_ref(), *chunk) == *want, "{what}, {budget} bytes, {chunk} tokens at once");
            }
            let used = stats.now();
            assert!(used.peak_bytes <= budget, "{what}: {used:?}");
        }
    }
    if in_groups == 0 {
        bfi_core::skip_test("no weight is stored in groups here; both kinds of experts were GGUF rows");
    }
}
