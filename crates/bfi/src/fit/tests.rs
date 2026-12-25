use super::*;
use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, MetaValue, TYPE_F32};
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

fn tiny_header() -> ModelHeader {
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".into(),
        MetaValue::String("qwen3".into()),
    );
    let bytes = write_gguf(&meta, &[f32_tensor("token_embd.weight", 8)]).unwrap();
    ModelHeader::from_bytes(&bytes).unwrap()
}

fn qwen3_header() -> ModelHeader {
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

fn qwen35_header() -> ModelHeader {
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

#[test]
fn json_shape_camel_case() {
    let h = tiny_header();
    let report = fit_from_header(&h, 4096, 10 * 1024 * 1024 * 1024, "cpu").unwrap();
    assert!(report.fits);
    assert_eq!(report.breakdown.weights, 32);
    // no block_count → no KV/state/activations; overhead is the 100 MiB runtime term
    assert_eq!(report.breakdown.kv, 0);
    assert_eq!(report.breakdown.state, 0);
    assert_eq!(report.breakdown.activations, 0);
    assert_eq!(report.breakdown.overhead, 100 * 1024 * 1024);
    assert_eq!(report.need_bytes, 32 + 100 * 1024 * 1024);
    assert_eq!(report.device, "cpu");
    // no KV growth: any ctx fits, so max is the search cap (262K)
    assert_eq!(report.max_ctx_that_fits, 262_144);
    let v = serde_json::to_value(&report).unwrap();
    assert!(v.get("needBytes").is_some());
    assert!(v.get("budgetBytes").is_some());
    assert!(v.get("maxCtxThatFits").is_some());
    assert!(v["breakdown"].get("weights").is_some());
    assert!(v["breakdown"].get("kv").is_some());
    assert!(v["breakdown"].get("state").is_some());
    assert!(v["breakdown"].get("activations").is_some());
    assert!(v["breakdown"].get("overhead").is_some());
}

#[test]
fn qwen3_kv_not_stub_zero() {
    let h = qwen3_header();
    let report = fit_from_header(&h, 1024, 10 * 1024 * 1024 * 1024, "cpu").unwrap();
    assert_eq!(report.breakdown.kv, 524_288);
    assert_eq!(report.breakdown.state, 0);
    // activations = (4 × 16 × 4) + (16 × 1024 × 4) = 256 + 65_536 = 65_792
    assert_eq!(report.breakdown.activations, 65_792);
    assert!(report.fits);
}

/// A small qwen3 draft (attention only, like the engine accepts) with an optional
/// trained context.
fn qwen3_draft_header(context_length: Option<u32>) -> ModelHeader {
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".into(),
        MetaValue::String("qwen3".into()),
    );
    meta.insert("qwen3.block_count".into(), MetaValue::U32(2));
    meta.insert("qwen3.embedding_length".into(), MetaValue::U32(8));
    meta.insert("qwen3.attention.head_count".into(), MetaValue::U32(2));
    meta.insert("qwen3.attention.head_count_kv".into(), MetaValue::U32(1));
    meta.insert("qwen3.attention.key_length".into(), MetaValue::U32(4));
    if let Some(n) = context_length {
        meta.insert("qwen3.context_length".into(), MetaValue::U32(n));
    }
    let bytes = write_gguf(&meta, &[f32_tensor("token_embd.weight", 8)]).unwrap();
    ModelHeader::from_bytes(&bytes).unwrap()
}

#[test]
fn regression_fit_counts_the_draft_model_beside_the_target() {
    let (t, d) = (qwen3_header(), qwen3_draft_header(None));
    let alone = fit_from_header(&t, 1024, 10 << 30, "cpu").unwrap();
    let draft = fit_from_header(&d, 1024, 10 << 30, "cpu").unwrap();
    let both = fit_with_draft(&t, &d, 1024, 10 << 30, "cpu").unwrap();
    assert!(draft.breakdown.kv > 0);
    let share = draft.breakdown.weights + draft.breakdown.kv;
    assert_eq!(both.breakdown.draft, share);
    assert_eq!(both.need_bytes, alone.need_bytes + share, "activations and overhead are not doubled");
    assert!(both.max_ctx_that_fits <= alone.max_ctx_that_fits);
    assert!(serde_json::to_value(&both).unwrap()["breakdown"].get("draft").is_some());
    assert!(serde_json::to_value(&alone).unwrap()["breakdown"].get("draft").is_none(), "unchanged JSON without a draft");

    // A budget the target alone fits at 1024 but not with the draft.
    let budget = alone.need_bytes + share / 2;
    let tight = fit_with_draft(&t, &d, 1024, budget, "cpu").unwrap();
    assert!(!tight.fits);
    assert!(fit_from_header(&t, 1024, budget, "cpu").unwrap().fits);
    let at_max = tight.max_ctx_that_fits;
    assert!(at_max < 1024);
    assert!(fit_with_draft(&t, &d, at_max, budget, "cpu").unwrap().fits);
    assert!(!fit_with_draft(&t, &d, at_max + 1, budget, "cpu").unwrap().fits);
}

#[test]
fn the_draft_kv_is_counted_at_its_own_trained_context_when_that_is_smaller() {
    let t = qwen3_header();
    let short = qwen3_draft_header(Some(64));
    let both = fit_with_draft(&t, &short, 1024, 10 << 30, "cpu").unwrap();
    let at_64 = fit_from_header(&short, 64, 10 << 30, "cpu").unwrap().breakdown;
    assert_eq!(both.breakdown.draft, at_64.weights + at_64.kv);
    // Below its trained context the target's context is the cap.
    let small = fit_with_draft(&t, &short, 16, 10 << 30, "cpu").unwrap();
    let at_16 = fit_from_header(&short, 16, 10 << 30, "cpu").unwrap().breakdown;
    assert_eq!(small.breakdown.draft, at_16.weights + at_16.kv);
}

#[test]
fn regression_a_draft_beside_a_saturated_estimate_does_not_wrap() {
    // regression: the draft was added with `+`: a panic, or in a release build a target
    // of absurd size that "fits".
    let mut target = qwen35_header();
    for key in ["time_step_rank", "group_count", "state_size", "conv_kernel"] {
        target.metadata.insert(format!("qwen35.ssm.{key}"), MetaValue::U64(u64::MAX));
    }
    let both = fit_with_draft(&target, &qwen3_draft_header(None), 8, 10 << 30, "cpu").unwrap();
    assert_eq!((both.need_bytes, both.fits, both.max_ctx_that_fits), (u64::MAX, false, 0));
}

#[test]
fn regression_a_recurrent_draft_is_refused() {
    let err = fit_with_draft(&qwen3_header(), &qwen35_header(), 1024, 10 << 30, "cpu")
        .expect_err("a recurrent draft cannot roll back");
    assert!(err.to_string().contains("recurrent state"), "{err}");
}

#[test]
fn qwen35_hybrid_kv_and_state() {
    let h = qwen35_header();
    let report = fit_from_header(&h, 8, 10 * 1024 * 1024 * 1024, "cpu").unwrap();
    assert_eq!(report.breakdown.kv, 256);
    assert_eq!(report.breakdown.state, 64);
    assert_eq!(report.device, "cpu");
}

/// Bonsai 2 27B header for `bfi fit --ctx 32768` (PRD §8 M3). Tiny dummy
/// tensor — does not allocate 27B. Layout matches runtime `FitShape`:
/// n_embd=5120, n_layer=48, GQA 40/8/128, qwen35 3+1 hybrid (no layer_types).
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
fn bonsai_27b_fit_json_ctx_32768_budget_36gib() {
    const GIB: u64 = 1 << 30;
    const BUDGET_36_GIB: u64 = 36 * GIB;
    const PTQ1_0: u64 = 5_950_000_000;
    const PQ2_0: u64 = 7_210_000_000;
    const CTX: usize = 32_768;

    let h = header_qwen35_27b();
    let report = fit_from_header(&h, CTX, BUDGET_36_GIB, "cpu").unwrap();
    // KV = 12 × 2 × 8 × 128 × 32768 × 4; state = 36 × 8 × 128 × 128 × 4
    assert_eq!(report.breakdown.kv, 3_221_225_472);
    assert_eq!(report.breakdown.state, 18_874_368);
    assert_eq!(report.breakdown.activations, 671_170_560);
    assert_eq!(report.budget_bytes, BUDGET_36_GIB);
    assert_eq!(report.device, "cpu");
    // Dummy weights=32; header-only still fits. Overlay HF-card sizes:
    // PTQ1_0 needBytes 9_966_128_000 vs budgetBytes 38_654_705_664.
    // PQ2_0  needBytes 11_226_128_000 vs budgetBytes 38_654_705_664.
    assert!(report.fits);
    let ptq_need = PTQ1_0
        + report.breakdown.kv
        + report.breakdown.state
        + report.breakdown.activations
        + report.breakdown.overhead;
    let pq2_need = PQ2_0
        + report.breakdown.kv
        + report.breakdown.state
        + report.breakdown.activations
        + report.breakdown.overhead;
    assert!(
        ptq_need <= BUDGET_36_GIB,
        "PTQ1_0 32K need_bytes={ptq_need} budget_bytes={BUDGET_36_GIB}"
    );
    assert!(
        pq2_need <= BUDGET_36_GIB,
        "PQ2_0 32K need_bytes={pq2_need} budget_bytes={BUDGET_36_GIB}"
    );
    let v = serde_json::to_value(&report).unwrap();
    assert_eq!(v["fits"], true);
    assert_eq!(v["budgetBytes"], BUDGET_36_GIB);
    assert!(v["maxCtxThatFits"].as_u64().unwrap() >= CTX as u64);
}

#[test]
fn regression_a_local_header_past_the_first_range_is_read_whole() {
    // regression: one 2 MiB read was all of it, so a large vocabulary (Qwen3's header is
    // over 5 MB) failed as "unexpected end of GGUF data".
    let vocab = MetaValue::String("v".repeat(bfi_gguf::HEADER_HINT_BYTES + 1));
    let bytes = write_gguf(&BTreeMap::from([("tokenizer.vocab".to_string(), vocab)]), &[f32_tensor("w", 8)]).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("big.gguf");
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(header_from_local(&path).unwrap().tensors[0].name, "w");
}

#[test]
fn header_from_local_prefix() {
    let h = tiny_header();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.gguf");
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".into(),
        MetaValue::String("qwen3".into()),
    );
    let bytes = write_gguf(&meta, &[f32_tensor("token_embd.weight", 8)]).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    let got = header_from_local(&path).unwrap();
    assert_eq!(got.weight_bytes().unwrap(), h.weight_bytes().unwrap());
}
