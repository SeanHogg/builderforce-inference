//! What published sizes hold a token, and what each way to make a product adds. That a step
//! takes no more is measured in `tests/step_memory.rs`.

use bfi_gguf::writer::TensorWrite;
use bfi_gguf::{MetaValue, TYPE_F16, TYPE_Q4_K, TYPE_Q8_0};

use super::*;
use crate::rope_scaling::tests::gguf;

/// Every packed weight has an integer kernel.
const JOINED: Products = Products { copied: false, apart: false, joined: true };
/// Every weight is F32.
const PLAIN: Products = Products { copied: false, apart: true, joined: false };
/// No packed weight has an integer kernel.
const COPIED: Products = Products { copied: true, apart: true, joined: false };

/// The plan of a header of `arch` that lists no weights.
fn plan(arch: &str, keys: &[(&str, u32)], kv: DType) -> StepMemory {
    let keys: Vec<(&str, MetaValue)> = keys.iter().map(|&(key, n)| (key, MetaValue::U32(n))).collect();
    crate::step_memory(gguf(arch, &keys, &[]).header(), kv).unwrap()
}

#[test]
fn qwen3_30b_a3b_holds_its_attention_and_an_experts_hidden_row() {
    let keys = [
        ("block_count", 48),
        ("embedding_length", 2048),
        ("feed_forward_length", 6144),
        ("attention.head_count", 32),
        ("attention.head_count_kv", 4),
        ("attention.key_length", 128),
        ("expert_count", 128),
        ("expert_used_count", 8),
        ("expert_feed_forward_length", 768),
    ];
    // Queries and outputs of 32 heads of 128, keys and values of 4.
    let per_token = 4 * (2 * 4096 + 2 * 512 + 768);
    assert_eq!(plan("qwen3moe", &keys, DType::F32), StepMemory { per_token, ..StepMemory::default() });
    assert_eq!(per_token, 39_936);
}

#[test]
fn glm_4_5_air_holds_its_attention_and_the_dense_layers_hidden_row() {
    let keys = [
        ("block_count", 47),
        ("nextn_predict_layers", 1),
        ("embedding_length", 4096),
        ("feed_forward_length", 10_944),
        ("attention.head_count", 96),
        ("attention.head_count_kv", 8),
        ("attention.key_length", 128),
        ("expert_count", 128),
        ("expert_used_count", 8),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", 1408),
        ("leading_dense_block_count", 1),
    ];
    let per_token = 4 * (2 * 12_288 + 2 * 1024 + 10_944);
    assert_eq!(plan("glm4moe", &keys, DType::F32), StepMemory { per_token, ..StepMemory::default() });
    assert_eq!(per_token, 150_272);
}

#[test]
fn the_compressed_attentions_hold_a_block_of_tokens_and_less_a_token_than_an_ffn_with_experts() {
    // The normed row, the sum, the rows that chose an expert and what it makes of them, beside
    // the dense layers' hidden row and the 8-bit copy of a row.
    let flash = [
        ("block_count", 48),
        ("nextn_predict_layers", 1),
        ("embedding_length", 2048),
        ("feed_forward_length", 10_240),
        ("attention.head_count", 20),
        ("attention.key_length", 576),
        ("attention.value_length", 512),
        ("attention.key_length_mla", 256),
        ("attention.value_length_mla", 256),
        ("attention.q_lora_rank", 768),
        ("attention.kv_lora_rank", 512),
        ("rope.dimension_count", 64),
        ("expert_count", 64),
        ("expert_used_count", 4),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", 1536),
        ("expert_gating_func", 2),
        ("leading_dense_block_count", 1),
    ];
    let per_token = 4 * (4 * 2048 + 10_240 + 584);
    // 434 tokens, each with three rows of 576 values a head and its hidden row twice.
    let fixed = 434 * 4 * (3 * 20 * 576 + 2 * 2048);
    assert_eq!(plan("deepseek2", &flash, DType::F32), StepMemory { per_token, fixed, ..StepMemory::default() });
    assert_eq!(per_token, 76_064);

    let v3 = [
        ("block_count", 61),
        ("embedding_length", 7168),
        ("feed_forward_length", 18_432),
        ("attention.head_count", 128),
        ("attention.key_length", 576),
        ("attention.value_length", 512),
        ("attention.key_length_mla", 192),
        ("attention.value_length_mla", 128),
        ("attention.q_lora_rank", 1536),
        ("attention.kv_lora_rank", 512),
        ("rope.dimension_count", 64),
        ("expert_count", 256),
        ("expert_used_count", 8),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", 2048),
        ("expert_gating_func", 2),
        ("leading_dense_block_count", 3),
    ];
    let per_token = 4 * (4 * 7168 + 18_432 + 2044);
    let fixed = 71 * 4 * (3 * 128 * 576 + 2 * 7168);
    assert_eq!(plan("deepseek2", &v3, DType::F32), StepMemory { per_token, fixed, ..StepMemory::default() });
    assert_eq!(per_token, 196_592);
}

#[test]
fn a_hybrid_holds_what_the_larger_of_its_two_attentions_does() {
    let plan = |interval| {
        let keys = [
            ("full_attention_interval", interval),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 32),
            ("ssm.group_count", 2),
            ("ssm.time_step_rank", 8),
            ("ssm.inner_size", 256),
        ];
        plan("qwen35", &keys, DType::F32)
    };
    // The query beside the gate, and the four of attention; with the FFN's hidden row of 512.
    assert_eq!(plan(2), StepMemory { per_token: 4 * (2 * 256 + 2 * 256 + 2 * 128 + 512), ..StepMemory::default() });
    // Both layers recurrent: Q, K and V, z and the heads' outputs twice, and 4 numbers a head.
    assert_eq!(plan(3), StepMemory { per_token: 4 * ((2 * 64 + 256) + 3 * 256 + 4 * 8 + 512), ..StepMemory::default() });
}

#[test]
fn a_local_layers_chunk_and_the_copy_of_a_packed_cache_do_not_grow_with_the_step() {
    let gemma = |window| plan("gemma3", &[("attention.sliding_window", window)], DType::F32);
    let (local, all) = (gemma(1024), gemma(32_768));
    assert_eq!(local, StepMemory { fixed: 2 * 4 * 1024 * 256, ..all });
    assert_eq!(all.fixed, 0, "a window as long as the context cuts nothing");

    let [f32, f16] = [DType::F32, DType::F16].map(|kv| plan("qwen3", &[], kv));
    // Keys and values of 128 numbers a position, at most 64 MiB of each.
    assert_eq!(f16, StepMemory { per_position: 2 * 4 * 128, most_copied: 2 * (64 << 20), ..f32 });
    assert_eq!((f32.fixed, f32.per_position), (0, 0));
    let copied = |n_ctx| f16.bytes(100, n_ctx) - f32.bytes(100, n_ctx);
    assert_eq!([0, 4096, 1 << 17, 1 << 20].map(copied), [0, 4 << 20, 128 << 20, 128 << 20]);
    let odd = |kv| plan("qwen3", &[("attention.key_length", 100)], kv);
    assert_eq!(odd(DType::Q8_0), odd(DType::F32), "no whole blocks, so the cache is F32");
}

#[test]
fn a_product_made_in_a_buffer_of_its_own_is_there_twice() {
    // The 8-bit copy of a row of 256 is 73 values.
    assert_eq!(JOINED.made(256, &[512, 256, 256]), 1024 + 73);
    assert_eq!(COPIED.made(256, &[512, 256, 256]), 1024 + 256 + 73);
    assert_eq!(COPIED.made(256, &[512, 64]), 2 * 512 + 73, "the first of them is the largest");

    assert_eq!(JOINED.heads_attention(256, 512, 256, false), 2 * 512 + 2 * 256);
    assert_eq!(COPIED.heads_attention(256, 512, 256, false), 256 + 1024 + 256 + 73);
    // A wide hidden row: the product, and the sum when that is not made with it.
    let added = |products: Products, post| products.heads_attention(4096, 256, 128, post);
    assert_eq!(added(JOINED, false), 4096 + 512 + 1168);
    assert_eq!((added(JOINED, true), added(PLAIN, false)), (256 + 73 + 2 * 4096, 256 + 73 + 2 * 4096));
}

#[test]
fn an_ffns_hidden_rows_stay_only_where_gate_and_up_are_one_region() {
    let ffn = |products: Products, act, folded| products.dense_ffn(256, 512, act, folded, false);
    assert_eq!(ffn(JOINED, Act::SwiGlu, false), FfnRows { peak: 512 + 146 + 256, kept: 512 });
    assert_eq!(ffn(JOINED, Act::SwiGlu, true), FfnRows { peak: 2 * 512 + 146 + 256, kept: 512 });
    let apart = FfnRows { peak: 256 + 3 * 512, kept: 0 };
    assert_eq!((ffn(PLAIN, Act::SwiGlu, false), ffn(JOINED, Act::GeGluTanh, false)), (apart, apart));
    assert_eq!(ffn(COPIED, Act::SwiGlu, false), FfnRows { peak: 256 + 3 * 512 + 73, kept: 0 });
}

/// Tensor `name` of 2 rows of 256, zeros of type `ty`.
fn weight(name: &str, ty: u32) -> TensorWrite {
    let ty = lookup_type(ty).unwrap();
    let data = vec![0; ty.bytes_for_elems(512).unwrap() as usize];
    TensorWrite { name: format!("blk.{name}.weight"), dims: vec![256, 2], ty, data }
}

#[test]
fn how_products_are_made_is_read_from_the_types_of_the_layers_that_run() {
    let of = |weights: &[(&str, u32)]| {
        let tensors: Vec<TensorWrite> = weights.iter().map(|&(name, ty)| weight(name, ty)).collect();
        Products::of(gguf("llama", &[], &tensors).header(), 1)
    };
    let all_of = |ty| ["0.attn_q", "0.attn_output", "0.ffn_gate", "0.ffn_up", "0.ffn_down"].map(|name| (name, ty));
    assert_eq!(of(&[]), JOINED, "a header without weights");
    assert_eq!(of(&all_of(TYPE_F32)), PLAIN);
    assert_eq!(of(&all_of(TYPE_F16)), COPIED);

    // This machine may have no integer kernels.
    let packed = if activation_block(TYPE_Q8_0, 256).is_some() { JOINED } else { COPIED };
    let mut weights = all_of(TYPE_Q8_0).to_vec();
    assert_eq!(of(&weights), packed);
    // The router's product is narrow, and block 1 does not run.
    weights.extend([("0.ffn_gate_inp", TYPE_F32), ("1.attn_q", TYPE_F16), ("1.ffn_down", TYPE_F32)]);
    assert_eq!(of(&weights), packed);
    if activation_block(TYPE_Q4_K, 256).is_some() && packed == JOINED {
        // Gate and up read different activation blocks.
        weights[2].1 = TYPE_Q4_K;
        assert_eq!(of(&weights), PLAIN);
    }
}

#[test]
fn a_plan_too_large_for_64_bits_is_the_largest_there_is() {
    let base = crate::family::registry::LLAMA.parse(gguf("llama", &[], &[]).header()).unwrap().base;
    let memory = StepMemory::of(1 << 70, FfnRows::default(), &base, DType::F32);
    assert_eq!(memory, StepMemory { per_token: u64::MAX, ..StepMemory::default() });
    assert_eq!((memory.bytes(2, 1), memory.and_fixed(u64::MAX).and_fixed(1).fixed), (u64::MAX, u64::MAX));
}
