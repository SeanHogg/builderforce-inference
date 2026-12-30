//! `deepseek2` through the registry, on the toy of [`super::mla_fixtures`] in each form its
//! files come in.

use super::mla_fixtures::{deepseek2, lite, softmax, stretched, unsplit, KV_RANK, N_PLAIN, N_ROT, ROW};
use super::mla_reference;
use super::moe_fixtures::{tensor, MoeToy, N_EMBD, N_HEAD};
use super::moe_tests::{assert_near, assert_no_adapter, assert_not_streamed, bits, logits, logits_onto, TOKENS};
use super::*;

/// Every toy whose stacks can be read by the reference, and how it is stretched.
fn toys() -> [(&'static str, MoeToy, Option<f32>); 6] {
    [
        ("two-step queries, sigmoid", deepseek2(), None),
        ("one-step queries, softmax", lite(softmax(deepseek2())), None),
        ("one-step queries, sigmoid", lite(deepseek2()), None),
        ("stretched as V3", stretched(deepseek2(), 1.0), Some(1.0)),
        ("stretched as V2, softmax", stretched(softmax(deepseek2()), 0.707), Some(0.707)),
        ("stretched without a log multiplier", stretched(lite(deepseek2()), 0.0), Some(0.0)),
    ]
}

fn whole(toy: &MoeToy) -> Vec<Vec<f32>> {
    logits(toy.load().unwrap().as_ref(), TOKENS.len())
}

#[test]
fn every_form_gives_the_logits_of_the_uncompressed_formula() {
    for (what, toy, stretch) in toys() {
        assert_near(what, &whole(&toy), &mla_reference::uncompressed(&toy, &TOKENS, stretch));
    }
}

#[test]
fn tokens_far_apart_are_turned_as_by_the_formula() {
    // Next to each other, tokens are turned almost alike whether the slow pairs are stretched or
    // not. Hundreds of positions apart, those pairs have made whole turns.
    let pos = [0, 90, 211, 340, 507, 760, 1021];
    for (what, toy, stretch) in toys() {
        let model = toy.load().unwrap();
        let mut state = SeqState::allocate(&model.state_layout());
        let rows: Vec<Vec<f32>> = model.forward_each(&TOKENS, &pos, &mut state).unwrap().into_iter().map(|l| l.values).collect();
        assert_near(what, &rows, &mla_reference::uncompressed_at(&toy, (&TOKENS, &pos), stretch));
    }
}

#[test]
fn the_forms_differ_so_that_none_can_stand_for_another() {
    let all: Vec<_> = toys().iter().map(|(_, toy, _)| bits(&whole(toy))).collect();
    for (i, one) in all.iter().enumerate() {
        assert!(all[..i].iter().all(|other| other != one), "toy {i}");
    }
}

#[test]
fn a_file_with_both_matrices_in_one_gives_the_bits_of_the_split_one() {
    for (what, toy) in [("two-step queries", deepseek2()), ("one-step queries", lite(softmax(deepseek2()))), ("stretched", stretched(deepseek2(), 1.0))] {
        let split = whole(&toy);
        let toy = unsplit(toy);
        assert!(toy.tensors.iter().any(|t| t.name == "blk.2.attn_kv_b.weight"));
        assert!(toy.tensors.iter().all(|t| !t.name.contains("attn_k_b") && !t.name.contains("attn_v_b")));
        assert_eq!(bits(&whole(&toy)), bits(&split), "{what}");
        assert_eq!(toy.load().unwrap().state_layout().head_dim, ROW, "{what}: the same compressed cache");
    }
}

/// `toy` with every tensor that holds a matrix per head in Q8_0, of made-up values.
fn packed(mut toy: MoeToy) -> MoeToy {
    for (i, t) in toy.tensors.iter_mut().enumerate().filter(|(_, t)| crate::mla::is_stack(&t.name)) {
        let blocks = t.dims.iter().product::<u64>() as usize / 32;
        (t.ty, t.data) = (bfi_gguf::lookup_type(TYPE_Q8_0).unwrap(), bfi_gguf::synthetic_blocks(TYPE_Q8_0, blocks, i as u32).unwrap());
    }
    toy
}

#[test]
fn a_tokens_bits_do_not_depend_on_its_batch_nor_on_the_threads_for_any_cache_type() {
    let packed_too = [packed(deepseek2()), packed(unsplit(deepseek2())), deepseek2().with_packed_experts()];
    for toy in [deepseek2(), lite(softmax(deepseek2()))].into_iter().chain(packed_too) {
        assert!(whole(&toy).iter().flatten().all(|v| v.is_finite()));
        let model = toy.load().unwrap();
        for kv_dtype in [DType::F32, DType::F16, DType::Q8_0] {
            let layout = StateLayout { kv_dtype, ..model.state_layout() };
            let run = |chunk| {
                let mut state = SeqState::allocate(&layout);
                assert_eq!(state.host().unwrap().k[0].dtype, kv_dtype);
                bits(&logits_onto(model.as_ref(), &mut state, chunk))
            };
            let want = run(TOKENS.len());
            for chunk in [1, 2, 3] {
                assert_eq!(run(chunk), want, "{kv_dtype:?} by {chunk}");
            }
            assert_eq!(bfi_core::with_sequential(|| run(TOKENS.len())), want, "{kv_dtype:?} on one thread");
        }
    }
}

#[test]
fn a_long_prompt_gives_the_bits_of_its_tokens_one_by_one() {
    // Over 16 tokens a step runs on the other thread pool, and packed caches are read from a copy.
    let mut toy = deepseek2();
    toy.set("context_length", MetaValue::U32(64));
    let model = toy.load().unwrap();
    let tokens: Vec<u32> = (0..40).map(|i| (i * 7 + 1) % 12).collect();
    let pos: Vec<i32> = (0..40).collect();
    for kv_dtype in [DType::F32, DType::F16, DType::Q8_0] {
        let layout = StateLayout { kv_dtype, ..model.state_layout() };
        let (mut one, mut all) = (SeqState::allocate(&layout), SeqState::allocate(&layout));
        let rows: Vec<Vec<f32>> = model.forward_each(&tokens, &pos, &mut all).unwrap().into_iter().map(|l| l.values).collect();
        let each: Vec<Vec<f32>> = tokens.iter().zip(&pos).map(|(&t, &p)| model.forward(&[t], &[p], &mut one).unwrap().values).collect();
        assert_eq!(bits(&rows), bits(&each), "{kv_dtype:?}");
    }
}

/// `toy` with only the layer that has no experts, before its MTP block.
fn without_experts(mut toy: MoeToy) -> MoeToy {
    let dense: Vec<_> = toy.tensors.iter().filter(|t| t.name.starts_with("blk.0.")).map(|t| t.name.clone()).collect();
    toy.tensors.retain(|t| !t.name.starts_with("blk.") || dense.contains(&t.name));
    toy.n_layer = 1;
    toy.set("block_count", MetaValue::U32(2));
    toy.meta.remove("deepseek2.expert_count");
    toy.meta.remove("deepseek2.expert_used_count");
    toy
}

#[test]
fn a_prompts_bits_do_not_depend_on_the_blocks_it_is_cut_into() {
    let mut toy = without_experts(stretched(deepseek2(), 1.0));
    toy.set("context_length", MetaValue::U32(64));
    let (_dir, file) = toy.open();
    let src = crate::weights::WeightSource::new(&file, None);
    let in_blocks_of = |block_tokens: usize| {
        let mut cfg = toy.family.parse(file.header()).unwrap();
        cfg.latent.as_mut().unwrap().block_tokens = block_tokens;
        crate::dense_model::assemble(toy.family, cfg, Arc::new(CpuBackend), None, &mut |b, name| src.optional(b, name)).unwrap()
    };
    let tokens: Vec<u32> = (0..45).map(|i| (i * 7 + 1) % 12).collect();
    let pos: Vec<i32> = (0..45).collect();
    for kv_dtype in [DType::F32, DType::F16, DType::Q8_0] {
        // A step onto an empty cache, then one onto what it left.
        let run = |block_tokens| {
            let model = in_blocks_of(block_tokens);
            let mut state = SeqState::allocate(&StateLayout { kv_dtype, ..model.state_layout() });
            let steps = [0..5, 5..45].map(|step| model.forward_each(&tokens[step.clone()], &pos[step], &mut state).unwrap());
            bits(&steps.into_iter().flatten().map(|l| l.values).collect::<Vec<_>>())
        };
        let want = run(1000);
        for block_tokens in [1, 3, 7, 16, 17, 39, 40] {
            assert_eq!(run(block_tokens), want, "{kv_dtype:?}, blocks of {block_tokens}");
        }
    }
}

#[test]
fn an_older_files_wider_matrices_are_in_the_weights_memory() {
    let of = |mut toy: MoeToy| {
        // The MTP block is in the file, and is not loaded.
        toy.tensors.retain(|t| !t.name.starts_with("blk.3."));
        let (_dir, file) = toy.open();
        weight_memory(file.header()).unwrap() - file.header().weight_bytes().unwrap()
    };
    assert_eq!(of(packed(deepseek2())), 0);
    // Per layer 128 rows a head of 64 numbers, F32 rather than two Q8_0 blocks.
    let key_rows = (3 * N_HEAD * N_PLAIN) as u64;
    assert_eq!(of(packed(unsplit(deepseek2()))), key_rows * (64 * 4 - 2 * 34));
    assert_eq!(of(unsplit(deepseek2())), 0, "F32 already");
}

#[test]
fn regression_the_plan_has_what_a_step_holds_for_every_family() {
    // regression: only this family's attention was counted, and no family's FFN.
    let of = |toy: MoeToy| {
        let (_dir, file) = toy.open();
        step_memory(file.header(), DType::F32).unwrap()
    };
    // The normed row, the sum, the rows that chose an expert and what it makes of them, and in
    // F32 the shared experts' gate, up and hidden rows of 128, with the 8-bit copy of one.
    let toys = [MoeToy::glm4moe(), MoeToy::qwen3moe()].map(of);
    assert_eq!(toys[0], StepMemory { per_token: 4 * (4 * 32 + 3 * 128 + 37), ..StepMemory::default() });
    assert_eq!(toys[1], StepMemory { per_token: 4 * (4 * 32 + 3 * 64 + 19), ..StepMemory::default() });
    let latent = of(deepseek2());
    assert_eq!(latent.per_token, toys[0].per_token, "the same FFNs, which hold more than the heads' outputs");
    assert!(latent.fixed > 0, "a block of tokens on its way through the compressed space");
}

#[test]
fn regression_a_block_that_is_not_loaded_is_not_in_the_weights_memory() {
    // regression: the MTP block of a file was counted with its experts, so a model that fits
    // was refused, or read from disk.
    for make in [MoeToy::glm4moe as fn() -> MoeToy, deepseek2] {
        let bytes = |toy: MoeToy| {
            let (_dir, file) = toy.open();
            (weight_memory(file.header()).unwrap(), file.header().weight_bytes().unwrap())
        };
        let mut without = make();
        without.tensors.retain(|t| !t.name.starts_with("blk.3."));
        let ((memory, in_file), (want, less)) = (bytes(make()), bytes(without));
        assert_eq!(memory, want);
        assert!(in_file > less, "the file is as large as it is");
    }
    let mtp = [tensor("blk.1.nextn.eh_proj.weight", &[64, 32])];
    let loads_it = crate::rope_scaling::tests::gguf("qwen35", &[("nextn_predict_layers", MetaValue::U32(1))], &mtp);
    assert_eq!(weight_memory(loads_it.header()).unwrap(), 64 * 32 * 4, "qwen35 loads its MTP block");
}

#[test]
fn a_position_is_one_row_in_memory_in_the_plan_and_in_a_snapshot() {
    let toy = deepseek2();
    let (_dir, file) = toy.open();
    let shape = check_header(file.header()).unwrap();
    assert_eq!(shape, KvShape { n_layer: 3, n_head_kv: 1, head_dim: KV_RANK + N_ROT, values: KvValues::InKeyRow, trained_ctx: 16 });
    assert_eq!(sequence_shape(file.header()).unwrap(), shape.into());
    let model = toy.load().unwrap();
    for (kv_dtype, row_bytes) in [(DType::F32, 4 * 96), (DType::F16, 2 * 96), (DType::Q8_0, 3 * 34)] {
        let planned = kv_plan::kv_bytes_per_token_as(&shape, kv_dtype);
        assert_eq!(planned, 3 * row_bytes, "{kv_dtype:?}");
        let mut state = SeqState::allocate(&StateLayout { kv_dtype, ..model.state_layout() });
        logits_onto(model.as_ref(), &mut state, TOKENS.len());
        let host = state.host().unwrap();
        assert_eq!((host.k.len(), host.v.len()), (3, 0), "no value is stored a second time");
        let held: usize = host.k.iter().map(|k| k.stored_bytes()).sum();
        assert_eq!(held as u64, 16 * planned, "{kv_dtype:?}: the whole context");
        assert_eq!(state.snapshot_bytes(TOKENS.len()) as u64, TOKENS.len() as u64 * planned, "{kv_dtype:?}");
    }
}

#[test]
fn a_prefix_that_is_restored_joined_from_pages_or_rolled_back_to_continues_with_the_same_bits() {
    let model = deepseek2().load().unwrap();
    let want = bits(&logits(model.as_ref(), TOKENS.len()));
    let start = || {
        let mut state = SeqState::allocate(&model.state_layout());
        let pos = [0, 1, 2, 3];
        model.forward(&TOKENS[..4], &pos, &mut state).unwrap();
        state
    };
    let rest = |mut state: SeqState| bits(&logits_onto(model.as_ref(), &mut state, 2));

    assert_eq!(rest(start().snapshot().unwrap().restore(4).unwrap()), want[4..]);
    let state = start();
    let pages = [0..2, 2..4].map(|rows| state.page(rows).unwrap());
    assert_eq!(rest(pages[1].join(&[&*pages[0], &*pages[1]], 4).unwrap()), want[4..]);

    let mut state = start();
    let saved = state.checkpoint().unwrap();
    // Other tokens than the ones to come, then taken back.
    model.forward(&[5, 6, 2], &[4, 5, 6], &mut state).unwrap();
    assert_eq!(state.roll_back(saved, 5).unwrap(), 5);
    assert!(state.rewind(4));
    assert_eq!(rest(state), want[4..]);
}

#[test]
fn a_layer_without_a_selection_bias_and_a_tied_output_load() {
    let mut toy = softmax(deepseek2());
    toy.drop_tensors("exp_probs_b.bias");
    assert_near("no selection bias", &whole(&toy), &mla_reference::uncompressed(&toy, &TOKENS, None));

    let embedding = toy.tensors.iter().find(|t| t.name == "token_embd.weight").unwrap().data.clone();
    toy.tensors.iter_mut().find(|t| t.name == "output.weight").unwrap().data = embedding;
    let written = whole(&toy);
    toy.tensors.retain(|t| t.name != "output.weight");
    assert_eq!(bits(&whole(&toy)), bits(&written), "tied");
}

#[test]
fn a_file_without_experts_is_dense_in_every_layer() {
    let mut toy = without_experts(lite(deepseek2()));
    assert_near("dense", &whole(&toy), &mla_reference::uncompressed(&toy, &TOKENS, None));
    toy.set("leading_dense_block_count", MetaValue::U32(0));
    assert!(toy.refusal().contains("deepseek2: no expert_count, though only 0 of 1 blocks are dense"), "{}", toy.refusal());
}

#[test]
fn a_missing_or_misshapen_attention_tensor_is_refused_by_name() {
    for name in ["attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv_a_mqa", "attn_kv_a_norm", "attn_k_b", "attn_v_b"] {
        let name = format!("blk.1.{name}.weight");
        let mut toy = deepseek2();
        toy.drop_tensors(&name);
        assert!(toy.refusal().contains(&format!("missing tensor {name}")), "{}", toy.refusal());
        toy.add(&name, &[N_EMBD + 1, 3]);
        assert!(toy.refusal().contains(name.trim_end_matches(".weight")), "{}", toy.refusal());
    }
    // As many numbers, the two widths of each head's matrix exchanged.
    let mut toy = deepseek2();
    toy.drop_tensors("blk.0.attn_k_b.weight");
    toy.add("blk.0.attn_k_b.weight", &[KV_RANK, N_PLAIN, N_HEAD]);
    assert!(toy.refusal().contains("blk.0.attn_k_b: shape [2, 128, 64] != expected [2, 64, 128]"), "{}", toy.refusal());
    let mut toy = unsplit(deepseek2());
    toy.drop_tensors("blk.0.attn_kv_b.weight");
    assert!(toy.refusal().contains("missing tensor blk.0.attn_k_b.weight"), "{}", toy.refusal());
}

#[test]
fn a_browser_a_gpu_and_an_adapter_are_refused_by_the_familys_name() {
    assert_not_streamed(&deepseek2());
    assert_no_adapter(&deepseek2());
}
