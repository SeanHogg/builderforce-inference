//! What a long step takes in memory: no more than the plan says, and so near to it that a plan
//! short of one row a token fails. A process of its own, for the allocator that counts.

// The end that memory can have is not used here.
#[allow(dead_code)]
mod memory;
mod toys;

use std::sync::Arc;

use bfi_core::{with_sequential, CpuBackend};
use bfi_gguf::writer::TensorWrite;
use bfi_gguf::GgufFile;
use bfi_models::{kv_cache, load_model, step_memory};
use memory::Alone;
use toys::{attention, dense, embeddings, experts, f32_tensor, ffn, gguf, ones, opened, zeros, ROW};

/// The tokens of the measured steps.
const N_TOKENS: usize = 512;
/// What a step takes beside the rows that are planned: lists of a few words a token, a hybrid's
/// conv history, the logits. Under half of a row a token.
const SLACK: usize = 192 << 10;

/// The bytes a step of `tokens` on an empty sequence takes at its fullest, once the threads have
/// what they keep from one step to the next.
fn took(alone: &Alone, file: &GgufFile, tokens: &[u32]) -> usize {
    let model = load_model(file, Arc::new(CpuBackend)).unwrap();
    let pos: Vec<i32> = (0..tokens.len() as i32).collect();
    model.forward(tokens, &pos, &mut model.new_state(tokens.len()).unwrap()).unwrap();
    let mut state = model.new_state(tokens.len()).unwrap();
    let (logits, took) = alone.peak(|| model.forward(tokens, &pos, &mut state).unwrap());
    assert!(logits.values.iter().all(|v| v.is_finite()));
    took
}

/// The bytes planned for a step of `n_tokens` with a hidden row of `n_embd`.
fn planned(file: &GgufFile, n_tokens: usize, n_embd: usize) -> usize {
    let step = step_memory(file.header(), kv_cache::kv_dtype()).unwrap();
    step.bytes(n_tokens as u64, n_tokens as u64) as usize + 4 * n_embd * n_tokens
}

/// A step of [`N_TOKENS`] takes what is planned, to less than one row a token.
fn assert_planned(alone: &Alone, file: &GgufFile) {
    // One row goes to one expert, and all others to the other: a copy of nearly every row.
    let mut tokens = vec![0; N_TOKENS];
    tokens[N_TOKENS - 1] = 1;
    let (took, planned) = (with_sequential(|| took(alone, file, &tokens)), planned(file, N_TOKENS, ROW));
    let row = 4 * ROW * N_TOKENS;
    assert!(took <= planned + SLACK, "{took} bytes, {planned} planned");
    assert!(took + row > planned + SLACK, "{took} bytes, {planned} planned: a row too few would not show");
}

#[test]
fn regression_a_step_of_dense_layers_takes_what_is_planned() {
    // regression: the plan had only the hidden row of each token.
    let alone = Alone::wait();
    assert_planned(&alone, &opened(dense(N_TOKENS)));
}

#[test]
fn regression_a_step_of_layers_with_experts_takes_what_is_planned() {
    // regression: the plan had only the hidden row of each token.
    let alone = Alone::wait();
    assert_planned(&alone, &opened(experts(N_TOKENS)));
}

/// Gated-delta layers of `heads` heads of 32, then one of full attention with 2 heads of `d`,
/// `n_layer` in all.
fn hybrid(n_layer: usize, heads: usize, d: usize) -> GgufFile {
    let out = 32 * heads;
    let keys = [
        ("block_count", n_layer),
        ("full_attention_interval", n_layer),
        ("embedding_length", ROW),
        ("feed_forward_length", ROW),
        ("context_length", N_TOKENS),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 2),
        ("attention.key_length", d),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 32),
        ("ssm.group_count", heads),
        ("ssm.time_step_rank", heads),
        ("ssm.inner_size", out),
    ];
    let mut tensors = embeddings();
    for i in 0..n_layer - 1 {
        let at = |name: &str| format!("blk.{i}.{name}");
        tensors.extend([
            ones(&at("attn_norm.weight"), ROW),
            zeros(&at("attn_qkv.weight"), &[ROW, 3 * out]),
            zeros(&at("attn_gate.weight"), &[ROW, out]),
            zeros(&at("ssm_beta.weight"), &[ROW, heads]),
            zeros(&at("ssm_alpha.weight"), &[ROW, heads]),
            zeros(&at("ssm_out.weight"), &[out, ROW]),
            f32_tensor(&at("ssm_conv1d.weight"), &[4, 3 * out], &vec![0.5; 4 * 3 * out]),
            ones(&at("ssm_dt.bias"), heads),
            f32_tensor(&at("ssm_a"), &[heads], &vec![-1.0; heads]),
            ones(&at("ssm_norm.weight"), 32),
        ]);
        tensors.extend(ffn(i, "post_attention_norm", ROW));
    }
    tensors.extend(attention(n_layer - 1, d, 2 * d, 2 * d, true));
    tensors.extend(ffn(n_layer - 1, "post_attention_norm", ROW));
    opened(gguf("qwen35", &keys, &tensors))
}

#[test]
fn regression_a_step_of_a_hybrid_takes_what_its_larger_layers_are_planned_to() {
    // regression: the plan had only the hidden row of each token.
    let alone = Alone::wait();
    assert_planned(&alone, &hybrid(2, 1, ROW / 2));
    assert_planned(&alone, &hybrid(3, 8, 32));
}

/// Many heads, so that a few tokens take much memory and little time.
const N_HEAD: usize = 1024;
const N_EMBD: usize = 16;
const KV_RANK: usize = 168;
const N_ROT: usize = 2;
const N_PLAIN: usize = 2;
const N_VALUE: usize = 1;
const N_FF: usize = 8;
const N_VOCAB: usize = 4;

/// An F32 weight of varied values.
fn varied(name: &str, dims: &[usize]) -> TensorWrite {
    let n: usize = dims.iter().product();
    let values: Vec<f32> = (0..n).map(|i| (i * 7919 % 2003) as f32 / 2003.0 + 0.01).collect();
    f32_tensor(name, dims, &values)
}

/// One dense layer of a lite `deepseek2`, whose queries come from one matrix.
fn latent(n_tokens: usize) -> GgufFile {
    let keys = [
        ("block_count", 1),
        ("embedding_length", N_EMBD),
        ("feed_forward_length", N_FF),
        ("context_length", n_tokens),
        ("attention.head_count", N_HEAD),
        ("attention.head_count_kv", 1),
        ("attention.key_length", KV_RANK + N_ROT),
        ("attention.value_length", KV_RANK),
        ("attention.key_length_mla", N_PLAIN + N_ROT),
        ("attention.value_length_mla", N_VALUE),
        ("attention.kv_lora_rank", KV_RANK),
        ("rope.dimension_count", N_ROT),
        ("leading_dense_block_count", 1),
    ];
    let tensors = [
        varied("token_embd.weight", &[N_EMBD, N_VOCAB]),
        varied("output_norm.weight", &[N_EMBD]),
        varied("blk.0.attn_norm.weight", &[N_EMBD]),
        varied("blk.0.attn_q.weight", &[N_EMBD, N_HEAD * (N_PLAIN + N_ROT)]),
        varied("blk.0.attn_kv_a_mqa.weight", &[N_EMBD, KV_RANK + N_ROT]),
        varied("blk.0.attn_kv_a_norm.weight", &[KV_RANK]),
        varied("blk.0.attn_k_b.weight", &[N_PLAIN, KV_RANK, N_HEAD]),
        varied("blk.0.attn_v_b.weight", &[KV_RANK, N_VALUE, N_HEAD]),
        varied("blk.0.attn_output.weight", &[N_HEAD * N_VALUE, N_EMBD]),
        varied("blk.0.ffn_norm.weight", &[N_EMBD]),
        varied("blk.0.ffn_gate.weight", &[N_EMBD, N_FF]),
        varied("blk.0.ffn_up.weight", &[N_EMBD, N_FF]),
        varied("blk.0.ffn_down.weight", &[N_FF, N_EMBD]),
    ];
    opened(gguf("deepseek2", &keys, &tensors))
}

#[test]
fn regression_a_long_prompt_takes_the_memory_that_is_planned() {
    // regression: every token's queries and weighted rows were held at once, 5.3 GiB for a
    // prompt of 32,768 tokens of GLM 4.7 Flash.
    let alone = Alone::wait();
    let n_tokens = 128;
    let file = latent(n_tokens);
    // The other rows of a step, and the kernels' own buffers, are small beside a block.
    let most = planned(&file, n_tokens, N_EMBD) + (8 << 20);
    let queries = n_tokens * N_HEAD * (KV_RANK + N_ROT) * 4;
    assert!(queries > most, "the whole prompt's queries alone, {queries} bytes, do not fit in {most}");
    let tokens: Vec<u32> = (0..n_tokens as u32).map(|i| i % N_VOCAB as u32).collect();
    let took = took(&alone, &file, &tokens);
    assert!(took <= most, "{took} bytes, at most {most} planned");
}
