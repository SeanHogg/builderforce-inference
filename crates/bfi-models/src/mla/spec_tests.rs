//! The published sizes' headers, the older form, and each refusal by name.

use bfi_core::DType;
use bfi_gguf::MetaValue;

use super::*;
use crate::family::registry::DEEPSEEK2;
use crate::family::FamilyConfig;
use crate::kv_plan::{kv_bytes_per_token_as, KvShape};
use crate::rope_scaling::tests::gguf;

type Key = (&'static str, MetaValue);

fn number((key, n): (&'static str, u32)) -> Key {
    (key, MetaValue::U32(n))
}

/// DeepSeek V3's, without what no loader reads.
fn v3() -> Vec<Key> {
    let numbers = [
        ("block_count", 61),
        ("embedding_length", 7168),
        ("feed_forward_length", 18_432),
        ("context_length", 163_840),
        ("vocab_size", 129_280),
        ("attention.head_count", 128),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 576),
        ("attention.value_length", 512),
        ("attention.key_length_mla", 192),
        ("attention.value_length_mla", 128),
        ("attention.q_lora_rank", 1536),
        ("attention.kv_lora_rank", 512),
        ("rope.dimension_count", 64),
        ("rope.scaling.original_context_length", 4096),
        ("expert_count", 256),
        ("expert_used_count", 8),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", 2048),
        ("expert_gating_func", 2),
        ("leading_dense_block_count", 3),
    ];
    let mut keys: Vec<Key> = numbers.map(number).to_vec();
    keys.extend([
        ("rope.scaling.type", MetaValue::String("yarn".into())),
        ("rope.scaling.factor", MetaValue::F32(40.0)),
        ("rope.scaling.yarn_log_multiplier", MetaValue::F32(0.1)),
    ]);
    keys
}

/// `keys` with `change` over them.
fn parse(mut keys: Vec<Key>, change: &[Key]) -> anyhow::Result<FamilyConfig> {
    keys.extend_from_slice(change);
    DEEPSEEK2.parse(gguf("deepseek2", &keys, &[]).header())
}

fn spec(keys: Vec<Key>, change: &[(&'static str, u32)]) -> LatentSpec {
    let change: Vec<Key> = change.iter().copied().map(number).collect();
    parse(keys, &change).unwrap().latent.expect("a compressed attention")
}

fn without(mut keys: Vec<Key>, prefix: &str) -> Vec<Key> {
    keys.retain(|(key, _)| !key.starts_with(prefix));
    keys
}

#[test]
fn v3_keeps_one_row_of_576_numbers_a_layer_and_position() {
    let cfg = parse(v3(), &[]).unwrap();
    let shape = cfg.base.kv_shape();
    assert_eq!(shape, KvShape { n_layer: 61, n_head_kv: 1, head_dim: 576, values: KvValues::InKeyRow, trained_ctx: 163_840 });
    assert_eq!(kv_bytes_per_token_as(&shape, DType::F16), 70_272);

    let spec = cfg.latent.unwrap();
    let ln40 = 40f32.ln();
    let scale = (1.0 + 0.1 * ln40).powi(2) / 192f32.sqrt();
    assert!((spec.q_scale / 576f32.sqrt() / scale - 1.0).abs() < 1e-5, "{}", spec.q_scale);
    let want = LatentSpec {
        n_embd: 7168,
        n_head: 128,
        q_rank: Some(1536),
        kv_rank: 512,
        n_rot: 64,
        n_plain: 128,
        n_value: 128,
        q_scale: spec.q_scale,
        block_tokens: 71,
    };
    assert_eq!((spec, spec.row()), (want, 576));

    let rope = cfg.rope(&DEEPSEEK2, 0);
    assert_eq!((rope.n_rot, rope.neox, rope.freq_base), (64, false, 10_000.0));
    assert!((rope.magnitude() - 1.0).abs() < 1e-5, "the scores have it: {}", rope.magnitude());
}

#[test]
fn a_block_of_tokens_stays_in_its_bytes_and_the_outputs_grow_with_the_step() {
    let spec = spec(v3(), &[]);
    // Three rows of 576 numbers a head, and a hidden row twice.
    let token = 4 * (3 * 128 * 576 + 2 * 7168);
    let memory = spec.step_memory();
    assert_eq!(memory, StepMemory { per_token: 4 * 128 * 128, fixed: 71 * token, ..StepMemory::default() });
    assert!(memory.fixed <= BLOCK_BYTES && memory.fixed + token > BLOCK_BYTES);
    assert_eq!((memory.bytes(0, 4096), memory.bytes(1000, 4096)), (memory.fixed, memory.fixed + 1000 * memory.per_token));
    // Tokens wider than a block go one by one.
    let widest = LatentSpec { n_embd: usize::MAX, ..spec };
    assert_eq!((widest.token_bytes(), LatentSpec { block_tokens: 1, ..widest }.step_memory().fixed), (u64::MAX, u64::MAX));
    let wide = parse(v3(), &[number(("embedding_length", 1 << 24))]).unwrap().latent.unwrap();
    assert_eq!(wide.block_tokens, 1);
}

#[test]
fn without_a_stretch_the_scores_are_scaled_by_a_query_heads_length_alone() {
    let spec = spec(without(v3(), "rope.scaling."), &[]);
    assert!((spec.q_scale - (576f32 / 192.0).sqrt()).abs() < 1e-5, "{}", spec.q_scale);
}

#[test]
fn an_older_file_has_a_heads_lengths_under_the_usual_names() {
    let older = [("attention.key_length", 192), ("attention.value_length", 160), ("attention.head_count_kv", 128)];
    let mla = ["attention.key_length_mla", "attention.value_length_mla"];
    let keys: Vec<Key> = v3().into_iter().filter(|(key, _)| !mla.contains(key)).collect();
    let got = spec(keys.clone(), &older);
    assert_eq!(got, LatentSpec { n_value: 160, ..spec(v3(), &[]) });
    let cfg = parse(keys, &older.map(number)).unwrap();
    assert_eq!(cfg.base.kv_shape(), parse(v3(), &[]).unwrap().base.kv_shape(), "the cache is compressed all the same");
    // Both named and 0 is neither named.
    assert_eq!(spec(v3(), &[older[0], older[1], older[2], (mla[0], 0), (mla[1], 0)]), got);
}

#[test]
fn the_lite_sizes_make_queries_with_one_matrix_whatever_the_header_says() {
    let rank = |change: &[(&'static str, u32)]| spec(v3(), change).q_rank;
    for lite in [&[("block_count", 27)][..], &[("block_count", 26)], &[("block_count", 28), ("nextn_predict_layers", 1)], &[("block_count", 48), ("vocab_size", 128_256)]] {
        assert_eq!(rank(lite), None, "{lite:?}");
    }
    for full in [&[("block_count", 28)][..], &[("block_count", 48)], &[("block_count", 60)]] {
        assert_eq!(rank(full), Some(1536), "{full:?}");
    }
    assert_eq!(rank(&[("attention.q_lora_rank", 0)]), None);
}

#[test]
fn a_header_this_attention_cannot_be_made_from_is_refused_by_key() {
    let refusal = |change: Key| {
        let err = parse(v3(), std::slice::from_ref(&change)).err();
        format!("{:#}", err.unwrap_or_else(|| panic!("{change:?} is accepted")))
    };
    for (change, want) in [
        (number(("attention.kv_lora_rank", 0)), "deepseek2: attention.kv_lora_rank: head_dim must be > 0"),
        (number(("attention.kv_lora_rank", 1 << 20)), "deepseek2: attention.kv_lora_rank: 128 heads of 1048576 are wider"),
        (number(("attention.key_length_mla", 0)), "only one of attention.key_length_mla and attention.value_length_mla is set"),
        (number(("attention.value_length_mla", 0)), "only one of attention.key_length_mla and attention.value_length_mla is set"),
        (number(("attention.key_length_mla", 1 << 20)), "deepseek2: a query head: 128 heads of 1048576 are wider"),
        (number(("attention.value_length_mla", 1 << 20)), "deepseek2: a value head: 128 heads of 1048576 are wider"),
        (number(("rope.dimension_count", 0)), "deepseek2.rope.dimension_count 0 is not a number of pairs"),
        (number(("rope.dimension_count", 63)), "deepseek2.rope.dimension_count 63 is not a number of pairs"),
        (number(("rope.dimension_count", 192)), "deepseek2.rope.dimension_count 192 leaves nothing of a query head of 192"),
        (("attention.temperature_scale", MetaValue::F32(0.5)), "deepseek2.attention.temperature_scale = 0.5 is not implemented"),
    ] {
        let err = refusal(change);
        assert!(err.contains(want), "{want}: {err}");
    }
    let err = parse(without(v3(), "attention.kv_lora_rank"), &[]).err().unwrap().to_string();
    assert_eq!(err, "missing GGUF metadata deepseek2.attention.kv_lora_rank");
    parse(v3(), &[("attention.temperature_scale", MetaValue::F32(0.0))]).unwrap();
}
