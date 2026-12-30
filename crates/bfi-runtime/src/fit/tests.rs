use super::header_fixture::{gguf, header, sizes};
use super::*;
use bfi_gguf::MetaValue;

const QWEN3: [u32; 5] = [4, 16, 4, 2, 8];

fn header_qwen3() -> ModelHeader {
    header("qwen3", QWEN3, None)
}

fn header_qwen35_types() -> ModelHeader {
    let kinds = ["linear_attention", "full_attention"].map(|kind| MetaValue::String(kind.into()));
    header("qwen35", [2, 8, 2, 1, 4], Some(kinds.into()))
}

fn header_qwen35_hybrid_default() -> ModelHeader {
    header("qwen35", [4, 16, 4, 2, 8], None)
}

fn header_qwen35_int_types() -> ModelHeader {
    header("qwen35", [2, 8, 2, 1, 4], Some(vec![MetaValue::U32(1), MetaValue::U32(0)]))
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
    // A token: 16 hidden values kept from the last FFN, Q and the output of 32, K and V of 16.
    // activations = (4 × 16 × 4) + ((16 + 112) × 1024 × 4) = 256 + 524_288 = 524_544
    assert_eq!(report.breakdown.activations, 524_544);
    assert_eq!(report.breakdown.overhead, RUNTIME_OVERHEAD_BYTES);
    assert_eq!(report.breakdown.weights, 32);
    assert_eq!(
        report.need_bytes,
        32 + 524_288 + 524_544 + RUNTIME_OVERHEAD_BYTES
    );
    assert!(report.fits);
    assert_eq!(report.device, "cpu");
}

#[test]
fn deepseek2_counts_one_compressed_row_a_position() {
    let mut keys = sizes([2, 16, 4, 1, 24]).to_vec();
    keys.extend([("attention.key_length_mla", 12), ("attention.value_length_mla", 8), ("attention.kv_lora_rank", 16)]);
    keys.extend([("rope.dimension_count", 8), ("leading_dense_block_count", 2)]);
    let header = ModelHeader::from_bytes(&gguf("deepseek2", &keys, None)).unwrap();
    // 16 compressed numbers and 8 of the key's, for all four heads, in each of two layers.
    for (kv_dtype, value) in [(DType::F32, 4), (DType::F16, 2)] {
        let shape = FitShape::from_header_as(&header, 10, kv_dtype).unwrap();
        assert_eq!(shape.kv_cache_bytes(), 2 * 10 * (16 + 8) * value, "{kv_dtype:?}");
    }
}

#[test]
fn regression_the_copy_of_a_packed_cache_is_of_the_context_asked_for() {
    // regression: it was as long as the context the model was trained for, 32,768 here.
    let header = header("qwen3", [1, 16, 2, 1, 16], None);
    let [f32, f16] = [DType::F32, DType::F16].map(|kv| FitShape::from_header_as(&header, 0, kv).unwrap());
    let copied = |n_ctx| FitShape { n_ctx, ..f16 }.activations_bytes() - FitShape { n_ctx, ..f32 }.activations_bytes();
    // 16 numbers of keys and 16 of values a position in F32, at most 64 MiB of each.
    assert_eq!([0, 1024, 4096, 1 << 21].map(copied), [0, 128 * 1024, 128 * 4096, 128 << 20]);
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
        kv_values: KvValues::Separate,
        n_embd: 1024,
        n_ctx: 4096,
        kv_dtype: DType::F32,
        delta_layer_values: None,
        step: StepMemory::default(),
    };
    assert_eq!(shape.kv_cache_bytes(), 1_073_741_824);
    let in_key_row = FitShape { kv_values: KvValues::InKeyRow, ..shape };
    assert_eq!(in_key_row.kv_cache_bytes(), 1_073_741_824 / 2, "values that are a part of the key rows");
    let b = shape.breakdown();
    assert_eq!(b.kv_cache, 1_073_741_824);
    assert_eq!(b.recurrent_state, 0);
    // decode 4*1024*4 = 16_384; prefill 1024*4096*4 = 16_777_216
    assert_eq!(b.activations, 16_384 + 16_777_216);
    assert_eq!(b.total(), shape.rss_bytes());
    let layered = FitShape { step: StepMemory { per_token: 10, fixed: 3, ..StepMemory::default() }, ..shape };
    assert_eq!(layered.rss_bytes(), b.total() + 4096 * 10 + 3, "what a layer holds beside the residual");
    // regression: a longer context was counted as one pass of all its tokens.
    let longer = FitShape { n_ctx: 32_768, ..layered };
    assert_eq!(longer.activations_bytes(), layered.activations_bytes(), "a pass is 4,096 tokens at most");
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
        kv_values: KvValues::Separate,
        n_embd: 1024,
        n_ctx: 4096,
        kv_dtype,
        delta_layer_values: None,
        step: StepMemory::default(),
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
        kv_values: KvValues::Separate,
        n_embd: 16,
        n_ctx: 1024,
        kv_dtype: DType::F32,
        delta_layer_values: None,
        step: StepMemory::default(),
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
        kv_values: KvValues::Separate,
        n_embd: 5120,
        n_ctx,
        kv_dtype: DType::F32,
        delta_layer_values: None,
        step: StepMemory::default(),
    }
}

/// Header-only 27B layout. Tiny dummy tensor — weights are not 27B of data.
fn header_qwen35_27b() -> ModelHeader {
    header("qwen35", [48, 5120, 40, 8, 128], None)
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
    // activations = (4 × 5120 × 4) + (5120 × 4096 × 4) = 83_968_000: a pass is 4,096 tokens at most
    let ptq = bonsai_27b_shape(PTQ1_0, CTX);
    assert_eq!(ptq.kv_cache_bytes(), 3_221_225_472);
    assert_eq!(ptq.recurrent_bytes(), 18_874_368);
    assert_eq!(ptq.activations_bytes(), 83_968_000);
    let need_ptq = ptq.rss_bytes();
    // needBytes vs budgetBytes (PTQ1_0): 9_378_925_440 vs 36 GiB (38_654_705_664).
    assert_eq!(
        need_ptq,
        PTQ1_0 + 3_221_225_472 + 18_874_368 + 83_968_000 + RUNTIME_OVERHEAD_BYTES
    );
    assert!(
        need_ptq <= BUDGET_36_GIB,
        "PTQ1_0 32K need_bytes={need_ptq} budget_bytes={BUDGET_36_GIB}"
    );

    let need_pq2 = bonsai_27b_shape(PQ2_0, CTX).rss_bytes();
    // needBytes vs budgetBytes (PQ2_0): 10_638_925_440 vs 38_654_705_664.
    assert!(
        need_pq2 <= BUDGET_36_GIB,
        "PQ2_0 32K need_bytes={need_pq2} budget_bytes={BUDGET_36_GIB}"
    );

    let h = header_qwen35_27b();
    let report = FitReport::from_header(&h, CTX, BUDGET_36_GIB, "cpu").unwrap();
    assert_eq!(report.breakdown.kv_cache, 3_221_225_472);
    assert_eq!(report.breakdown.recurrent_state, 18_874_368);
    // Beside the residual, a token of a full layer has Q's rows with the gate's (10_240), the two
    // cut from them (10_240), K and V (2_048), and the 16 hidden values of the header's FFN:
    // 22_544 values, 369_360_896 bytes a pass.
    assert_eq!(report.breakdown.activations, 83_968_000 + 369_360_896);
    // Dummy 8-f32 tensor: weights=32. Header path still fits 36 GiB.
    assert!(report.fits, "header-only 27B 32K need={}", report.need_bytes);
    assert_eq!(report.device, "cpu");
    assert_eq!(report.budget_bytes, BUDGET_36_GIB);
    assert!(need_ptq <= report.budget_bytes);
}

#[test]
fn fit_path_is_header_only() {
    let h = header_qwen3();
    let bytes = gguf("qwen3", &sizes(QWEN3), None);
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
