//! How paged experts lie in memory: in the file's rows, and as large as the plan says. That they
//! give the bits of experts in groups is shown in `tests/paged_rows.rs`.

use bfi_core::{Storage, Tensor};
use bfi_gguf::{le_bytes_of, lookup_type, synthetic_blocks, synthetic_floats, TYPE_F32, TYPE_Q5_0, TYPE_Q5_K};

use super::super::moe_fixtures::N_EMBD;
use super::*;
use crate::weights::{place_matrix_in, place_stacked};

fn projections(expert: &Expert) -> [&Tensor; 3] {
    [&expert.gate, &expert.up, &expert.down]
}

/// `toy` with experts in Q5_0, which are held as Q8_0.
fn with_converted_experts(mut toy: MoeToy) -> MoeToy {
    for t in toy.tensors.iter_mut().filter(|t| t.name.ends_with("_exps.weight")) {
        let blocks = t.dims.iter().product::<u64>() as usize / 32;
        (t.ty, t.data) = (lookup_type(TYPE_Q5_0).unwrap(), synthetic_blocks(TYPE_Q5_0, blocks, 1).unwrap());
    }
    toy
}

/// Experts of 40 hidden values, so that the 40 rows of a gate and an up, in Q8_0, end in the middle
/// of a group of 16. The down's rows of 40 are not whole blocks: it is F32.
fn with_40_rows() -> MoeToy {
    let mut toy = MoeToy::qwen3moe();
    toy.set("expert_feed_forward_length", MetaValue::U32(40));
    for t in toy.tensors.iter_mut().filter(|t| t.name.ends_with("_exps.weight")) {
        let (dims, ty, data) = if t.name.contains("ffn_down") {
            ([40, N_EMBD, N_EXPERT], TYPE_F32, le_bytes_of(&synthetic_floats(40 * N_EMBD * N_EXPERT, 1)))
        } else {
            ([N_EMBD, 40, N_EXPERT], TYPE_Q8_0, synthetic_blocks(TYPE_Q8_0, N_EMBD * 40 * N_EXPERT / 32, 1).unwrap())
        };
        (t.dims, t.ty, t.data) = (dims.map(|d| d as u64).to_vec(), lookup_type(ty).unwrap(), data);
    }
    toy
}

#[test]
fn regression_the_plan_counts_no_rows_that_fill_a_group() {
    // regression: a paged expert was counted with its 40 rows filled up to 48.
    let (_dir, file) = open(&with_40_rows());
    let sizes = sizes(&file);
    let (gate, down) = ((N_EMBD / 32 * 34 * 40) as u64, (4 * 40 * N_EMBD) as u64);
    let one = 2 * gate + down;
    assert_eq!(sizes.min_budget, N_USED as u64 * one + bfi_gguf::read_room(down));
    let all = N_MOE_LAYER * N_EXPERT as u64 * one;
    assert_eq!((sizes.memory_bytes, sizes.total_bytes), (all, all));
}

#[test]
fn regression_a_paged_expert_stays_in_the_files_rows_and_a_resident_one_does_not() {
    // regression: every paged expert was reordered into groups for the matmuls, however soon it went.
    let (n_in, n_out) = (256, 48);
    let mut in_groups = 0;
    for ty in [TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0] {
        let ty = lookup_type(ty).unwrap();
        let bytes = synthetic_blocks(ty.id, n_in * n_out / ty.block_elems, 3).unwrap();
        let grouped = |w: &Tensor| matches!(w.storage, Storage::Interleaved(_));
        let fastest = CpuBackend.upload_quant(&[n_out, n_in], DType::from_ggml(ty.id).unwrap(), &bytes).unwrap();
        in_groups += usize::from(grouped(&fastest));

        let resident = place_stacked(&CpuBackend, "a stack", ty.id, [n_in, n_out, 1], &bytes).unwrap().remove(0);
        assert_eq!(grouped(&resident), grouped(&fastest), "{}: as any weight of the model", ty.name);
        // Also when the memory it is offered is in groups.
        for spare in [None, Some(resident)] {
            let paged = place_matrix_in(&CpuBackend, "a stack", ty.id, [n_in as u64, n_out as u64], &bytes, spare).unwrap();
            let Storage::Quant { bytes: rows, .. } = &paged.storage else { panic!("{} was reordered", ty.name) };
            assert!(*rows == bytes, "{}: the file's bytes", ty.name);
        }
    }
    if in_groups == 0 {
        bfi_core::skip_test("no weight is stored in groups here; resident experts are GGUF rows too");
    }
}

#[test]
fn paged_experts_take_the_memory_the_plan_counts() {
    for toy in toys().chain([with_converted_experts(MoeToy::qwen3moe()), with_40_rows()]) {
        let (_dir, file) = open(&toy);
        let sizes = sizes(&file);
        let store = paged(&toy, &file, 2 * sizes.memory_bytes + sizes.min_budget);
        let all: Vec<u32> = (0..N_EXPERT as u32).collect();
        let mut taken = 0;
        for layer in (0..toy.n_layer).filter(|&layer| store.capacity(layer) > 0) {
            for expert in store.get(layer, &all).unwrap() {
                for w in projections(&expert) {
                    assert!(!matches!(w.storage, Storage::Interleaved(_)), "{}, blk.{layer}", toy.family.name);
                    taken += w.stored_bytes() as u64;
                }
            }
        }
        assert_eq!(taken, sizes.memory_bytes, "{}", toy.family.name);
    }
}
