use super::*;
use bfi_gguf::MetaValue;
use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, TYPE_F32};
use std::collections::BTreeMap;

fn f32_tensor(name: &str, n: u64) -> TensorWrite {
    let mut data = Vec::new();
    for _ in 0..n {
        data.extend_from_slice(&1.0f32.to_le_bytes());
    }
    TensorWrite {
        name: name.into(),
        dims: vec![n],
        ty: lookup_type(TYPE_F32).unwrap(),
        data,
    }
}

fn header_qwen3() -> ModelHeader {
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".into(),
        MetaValue::String("qwen3".into()),
    );
    meta.insert("qwen3.block_count".into(), MetaValue::U32(4));
    meta.insert("qwen3.embedding_length".into(), MetaValue::U32(16));
    meta.insert("qwen3.attention.head_count".into(), MetaValue::U32(4));
    meta.insert("qwen3.attention.head_count_kv".into(), MetaValue::U32(2));
    meta.insert("qwen3.attention.key_length".into(), MetaValue::U32(8));
    let bytes = write_gguf(&meta, &[f32_tensor("token_embd.weight", 8)]).unwrap();
    ModelHeader::from_bytes(&bytes).unwrap()
}

fn header_qwen35_types() -> ModelHeader {
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".into(),
        MetaValue::String("qwen35".into()),
    );
    meta.insert("qwen35.block_count".into(), MetaValue::U32(2));
    meta.insert("qwen35.embedding_length".into(), MetaValue::U32(8));
    meta.insert("qwen35.attention.head_count".into(), MetaValue::U32(2));
    meta.insert("qwen35.attention.head_count_kv".into(), MetaValue::U32(1));
    meta.insert("qwen35.attention.key_length".into(), MetaValue::U32(4));
    meta.insert(
        "qwen35.attention.layer_types".into(),
        MetaValue::Array(vec![
            MetaValue::String("linear_attention".into()),
            MetaValue::String("full_attention".into()),
        ]),
    );
    let bytes = write_gguf(&meta, &[f32_tensor("token_embd.weight", 8)]).unwrap();
    ModelHeader::from_bytes(&bytes).unwrap()
}

fn header_qwen35_hybrid_default() -> ModelHeader {
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".into(),
        MetaValue::String("qwen35".into()),
    );
    meta.insert("qwen35.block_count".into(), MetaValue::U32(4));
    meta.insert("qwen35.embedding_length".into(), MetaValue::U32(16));
    meta.insert("qwen35.attention.head_count".into(), MetaValue::U32(4));
    meta.insert("qwen35.attention.head_count_kv".into(), MetaValue::U32(2));
    meta.insert("qwen35.attention.key_length".into(), MetaValue::U32(8));
    let bytes = write_gguf(&meta, &[f32_tensor("token_embd.weight", 8)]).unwrap();
    ModelHeader::from_bytes(&bytes).unwrap()
}

fn header_qwen35_int_types() -> ModelHeader {
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".into(),
        MetaValue::String("qwen35".into()),
    );
    meta.insert("qwen35.block_count".into(), MetaValue::U32(2));
    meta.insert("qwen35.embedding_length".into(), MetaValue::U32(8));
    meta.insert("qwen35.attention.head_count".into(), MetaValue::U32(2));
    meta.insert("qwen35.attention.head_count_kv".into(), MetaValue::U32(1));
    meta.insert("qwen35.attention.key_length".into(), MetaValue::U32(4));
    meta.insert(
        "qwen35.attention.layer_types".into(),
        MetaValue::Array(vec![MetaValue::U32(1), MetaValue::U32(0)]),
    );
    let bytes = write_gguf(&meta, &[f32_tensor("token_embd.weight", 8)]).unwrap();
    ModelHeader::from_bytes(&bytes).unwrap()
}

#[test]
fn fit_breakdown_total() {
    let b = FitBreakdown {
        weights: 1_000_000_000,
        kv_cache: 100_000_000,
        recurrent_state: 10_000_000,
        activations: 2_000_000_000,
        overhead: 100_000_000,
    };
    assert_eq!(b.total(), 3_210_000_000);
}

#[test]
fn qwen3_all_full_attn_kv_formula() {
    let h = header_qwen3();
    let ctx = 1024usize;
    let report = FitReport::from_header(&h, ctx, 10 * 1024 * 1024 * 1024, "cpu").unwrap();
    // KV = 4 × 2 × 2 × 8 × 1024 × 4 = 524_288
    assert_eq!(report.breakdown.kv_cache, 524_288);
    assert_eq!(report.breakdown.recurrent_state, 0);
    // activations = (4 × 16 × 4) + (16 × 1024 × 4) = 256 + 65_536 = 65_792
    assert_eq!(report.breakdown.activations, 65_792);
    assert_eq!(report.breakdown.overhead, RUNTIME_OVERHEAD_BYTES);
    assert_eq!(report.breakdown.weights, 32);
    assert_eq!(
        report.need_bytes,
        32 + 524_288 + 65_792 + RUNTIME_OVERHEAD_BYTES
    );
    assert!(report.fits);
    assert_eq!(report.device, "cpu");
}

#[test]
fn qwen35_layer_types_splits_kv_and_state() {
    let h = header_qwen35_types();
    let ctx = 8usize;
    let report = FitReport::from_header(&h, ctx, 10 * 1024 * 1024 * 1024, "cuda").unwrap();
    // 1 full layer: KV = 1 × 2 × 1 × 4 × 8 × 4 = 256
    assert_eq!(report.breakdown.kv_cache, 256);
    // 1 delta layer: state = 1 × 1 × 4 × 4 × 4 = 64
    assert_eq!(report.breakdown.recurrent_state, 64);
    assert_eq!(report.device, "cuda");
    assert!(report.fits);
}

#[test]
fn qwen35_int_layer_types_match_strings() {
    let a = FitReport::from_header(&header_qwen35_types(), 8, u64::MAX, "cpu").unwrap();
    let b = FitReport::from_header(&header_qwen35_int_types(), 8, u64::MAX, "cpu").unwrap();
    assert_eq!(a.breakdown.kv_cache, b.breakdown.kv_cache);
    assert_eq!(a.breakdown.recurrent_state, b.breakdown.recurrent_state);
}

#[test]
fn qwen35_default_hybrid_three_plus_one() {
    let h = header_qwen35_hybrid_default();
    let ctx = 1024usize;
    let report = FitReport::from_header(&h, ctx, u64::MAX, "cpu").unwrap();
    // layers 0,1,2 recurrent; 3 full → 1 full, 3 delta
    // KV = 1 × 2 × 2 × 8 × 1024 × 4 = 131_072
    assert_eq!(report.breakdown.kv_cache, 131_072);
    // state = 3 × 2 × 8 × 8 × 4 = 1_536
    assert_eq!(report.breakdown.recurrent_state, 1_536);
}

#[test]
fn max_ctx_binary_search_and_zero_when_fixed_exceeds_budget() {
    let h = header_qwen3();
    let at_1000 = FitReport::from_header(&h, 1000, u64::MAX, "cpu").unwrap();
    let report = FitReport::from_header(&h, 10_000, at_1000.need_bytes, "cpu").unwrap();
    assert!(!report.fits);
    assert_eq!(report.max_ctx_that_fits, 1000);

    let too_small = FitReport::from_header(&h, 1024, 1, "cpu").unwrap();
    assert!(!too_small.fits);
    assert_eq!(too_small.max_ctx_that_fits, 0);
}

#[test]
fn synthetic_shape_1gib_kv_matches_closed_form() {
    // n_layer=32 full attn, n_kv_heads=8, head_dim=128, n_ctx=4096
    // KV = 32 × 2 × 8 × 128 × 4096 × 4 = 1_073_741_824
    let shape = FitShape {
        weights: 2_000_000_000,
        full_attn_layers: 32,
        delta_net_layers: 0,
        n_kv_heads: 8,
        head_dim: 128,
        n_embd: 1024,
        n_ctx: 4096,
        kv_dtype: DType::F32,
        delta_layer_values: None,
    };
    assert_eq!(shape.kv_cache_bytes(), 1_073_741_824);
    let b = shape.breakdown();
    assert_eq!(b.kv_cache, 1_073_741_824);
    assert_eq!(b.recurrent_state, 0);
    // decode 4*1024*4 = 16_384; prefill 1024*4096*4 = 16_777_216
    assert_eq!(b.activations, 16_384 + 16_777_216);
    assert_eq!(b.total(), shape.rss_bytes());
    // 4 KiB allocator rounding is << 5% of ~3 GiB
    let observed = b.total().saturating_add(4096);
    assert!(b.rss_error_pct(observed) < 5.0);
}

#[test]
fn regression_fit_sizes_a_q8_0_cache_at_34_of_128_f32_bytes() {
    // regression: the fit sized every KV cache at 4 bytes a value, so a q8_0 / f16
    // load (LoadOptions.kvDtype, BFI_KV_TYPE) was budgeted as f32. The row size is
    // now `kv_cache::row_bytes`, the load's own: q8_0 is 34 bytes per 32 values.
    let shape = |kv_dtype| FitShape {
        weights: 0,
        full_attn_layers: 28,
        delta_net_layers: 2,
        n_kv_heads: 8,
        head_dim: 128,
        n_embd: 1024,
        n_ctx: 4096,
        kv_dtype,
        delta_layer_values: None,
    };
    let f32_kv = shape(DType::F32).kv_cache_bytes();
    assert_eq!(f32_kv, 28 * 2 * 4096 * 8 * 128 * 4);
    assert_eq!(shape(DType::Q8_0).kv_cache_bytes() * 128, f32_kv * 34);
    assert_eq!(shape(DType::F16).kv_cache_bytes() * 2, f32_kv);
    assert_eq!(shape(DType::Q8_0).recurrent_bytes(), shape(DType::F32).recurrent_bytes(), "the recurrent state stays f32");
    let odd = FitShape { head_dim: 100, ..shape(DType::Q8_0) };
    assert_eq!(odd.kv_cache_bytes(), FitShape { head_dim: 100, ..shape(DType::F32) }.kv_cache_bytes(), "not whole blocks: allocated (and sized) as f32");
    let h = header_qwen35_27b();
    let at = |kv| FitReport::from_header_as(&h, 8192, 20 << 30, "cpu", kv).unwrap();
    let (f32_report, q8_report) = (at(DType::F32), at(DType::Q8_0));
    assert_eq!(q8_report.breakdown.kv_cache * 128, f32_report.breakdown.kv_cache * 34);
    assert!(q8_report.max_ctx_that_fits > f32_report.max_ctx_that_fits, "the same budget serves more q8_0 context");
}

#[test]
fn synthetic_hybrid_shape_splits_kv_and_state() {
    let shape = FitShape {
        weights: 64,
        full_attn_layers: 1,
        delta_net_layers: 3,
        n_kv_heads: 2,
        head_dim: 8,
        n_embd: 16,
        n_ctx: 1024,
        kv_dtype: DType::F32,
        delta_layer_values: None,
    };
    // KV = 1 × 2 × 2 × 8 × 1024 × 4 = 131_072
    assert_eq!(shape.kv_cache_bytes(), 131_072);
    // state = 3 × 2 × 8 × 8 × 4 = 1_536
    assert_eq!(shape.recurrent_bytes(), 1_536);
    let h = header_qwen35_hybrid_default();
    let report = FitReport::from_header(&h, 1024, u64::MAX, "cpu").unwrap();
    assert_eq!(report.breakdown.kv_cache, shape.kv_cache_bytes());
    assert_eq!(report.breakdown.recurrent_state, shape.recurrent_bytes());
}

/// Bonsai 2 27B closed form (PRD §3 / §8 M3). Never allocates 27B of RAM.
///
/// | Field | Value | Source |
/// |---|---|---|
/// | n_embd | 5120 | PRD M1 bench-kernel default |
/// | n_layer | 48 | `SYNTH_LAYERS` in `crates/bfi/src/bench_kernel.rs` |
/// | n_head / n_kv / head_dim | 40 / 8 / 128 | Qwen GQA at width 5120 |
/// | layer kinds | 12 full + 36 delta | qwen35 3+1 `(il+1)%4==0` |
/// | PTQ1_0 / PQ2_0 weights | 5.95e9 / 7.21e9 | HF card, decimal GB (PRD §3) |
fn bonsai_27b_shape(weights: u64, n_ctx: usize) -> FitShape {
    FitShape {
        weights,
        full_attn_layers: 12,
        delta_net_layers: 36,
        n_kv_heads: 8,
        head_dim: 128,
        n_embd: 5120,
        n_ctx,
        kv_dtype: DType::F32,
        delta_layer_values: None,
    }
}

/// Header-only 27B layout. Tiny dummy tensor — weights are not 27B of data.
fn header_qwen35_27b() -> ModelHeader {
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".into(),
        MetaValue::String("qwen35".into()),
    );
    meta.insert("qwen35.block_count".into(), MetaValue::U32(48));
    meta.insert("qwen35.embedding_length".into(), MetaValue::U32(5120));
    meta.insert("qwen35.attention.head_count".into(), MetaValue::U32(40));
    meta.insert("qwen35.attention.head_count_kv".into(), MetaValue::U32(8));
    meta.insert("qwen35.attention.key_length".into(), MetaValue::U32(128));
    let bytes = write_gguf(&meta, &[f32_tensor("token_embd.weight", 8)]).unwrap();
    ModelHeader::from_bytes(&bytes).unwrap()
}

#[test]
fn bonsai_27b_ctx32k_fits_36gib_or_documents_need() {
    const GIB: u64 = 1 << 30;
    const BUDGET_36_GIB: u64 = 36 * GIB;
    // HF card (PRD §3). Decimal GB; this test does not map 36 GB of RAM.
    const PTQ1_0: u64 = 5_950_000_000;
    const PQ2_0: u64 = 7_210_000_000;
    const CTX: usize = 32_768;

    // KV = 12 × 2 × 8 × 128 × 32768 × 4 = 3_221_225_472
    // recurrent = 36 × 8 × 128 × 128 × 4 = 18_874_368
    // activations = (4 × 5120 × 4) + (5120 × 32768 × 4) = 671_170_560
    let ptq = bonsai_27b_shape(PTQ1_0, CTX);
    assert_eq!(ptq.kv_cache_bytes(), 3_221_225_472);
    assert_eq!(ptq.recurrent_bytes(), 18_874_368);
    assert_eq!(ptq.activations_bytes(), 671_170_560);
    let need_ptq = ptq.rss_bytes();
    // needBytes vs budgetBytes (PTQ1_0): 9_966_128_000 vs 36 GiB (38_654_705_664).
    assert_eq!(
        need_ptq,
        PTQ1_0 + 3_221_225_472 + 18_874_368 + 671_170_560 + RUNTIME_OVERHEAD_BYTES
    );
    assert!(
        need_ptq <= BUDGET_36_GIB,
        "PTQ1_0 32K need_bytes={need_ptq} budget_bytes={BUDGET_36_GIB}"
    );

    let need_pq2 = bonsai_27b_shape(PQ2_0, CTX).rss_bytes();
    // needBytes vs budgetBytes (PQ2_0): 11_226_128_000 vs 38_654_705_664.
    assert!(
        need_pq2 <= BUDGET_36_GIB,
        "PQ2_0 32K need_bytes={need_pq2} budget_bytes={BUDGET_36_GIB}"
    );

    let h = header_qwen35_27b();
    let report = FitReport::from_header(&h, CTX, BUDGET_36_GIB, "cpu").unwrap();
    assert_eq!(report.breakdown.kv_cache, 3_221_225_472);
    assert_eq!(report.breakdown.recurrent_state, 18_874_368);
    assert_eq!(report.breakdown.activations, 671_170_560);
    // Dummy 8-f32 tensor: weights=32. Header path still fits 36 GiB.
    assert!(report.fits, "header-only 27B 32K need={}", report.need_bytes);
    assert_eq!(report.device, "cpu");
    assert_eq!(report.budget_bytes, BUDGET_36_GIB);
    assert!(need_ptq <= report.budget_bytes);
}

#[test]
fn fit_path_is_header_only() {
    let h = header_qwen3();
    let bytes = {
        let mut meta = BTreeMap::new();
        meta.insert(
            "general.architecture".into(),
            MetaValue::String("qwen3".into()),
        );
        meta.insert("qwen3.block_count".into(), MetaValue::U32(4));
        meta.insert("qwen3.embedding_length".into(), MetaValue::U32(16));
        meta.insert("qwen3.attention.head_count".into(), MetaValue::U32(4));
        meta.insert("qwen3.attention.head_count_kv".into(), MetaValue::U32(2));
        meta.insert("qwen3.attention.key_length".into(), MetaValue::U32(8));
        write_gguf(&meta, &[f32_tensor("token_embd.weight", 8)]).unwrap()
    };
    let dir = std::env::temp_dir();
    let path = dir.join(format!(
        "bfi-fit-{}-{}.gguf",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::write(&path, &bytes).unwrap();
    let from_path = fit(&path, 1024, 10 * 1024 * 1024 * 1024).unwrap();
    let _ = std::fs::remove_file(&path);
    let from_header = FitReport::from_header(&h, 1024, 10 * 1024 * 1024 * 1024, "cpu").unwrap();
    assert_eq!(from_path.need_bytes, from_header.need_bytes);
    assert_eq!(from_path.breakdown.kv_cache, from_header.breakdown.kv_cache);
    assert_eq!(from_path.device, "cpu");
}
