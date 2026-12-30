//! Parsing `load` options.

use serde_json::json;

use super::*;

#[test]
fn the_file_and_the_memory_for_experts_are_the_targets_alone() {
    let o = LoadOptions::from_json(Some(&json!({ "modelPath": "C:/models/a b.gguf", "expertMemory": "24GiB" })));
    assert_eq!((o.model_path.as_deref(), o.expert_memory.as_deref()), (Some("C:/models/a b.gguf"), Some("24GiB")));
    let d = o.for_draft();
    assert_eq!((d.model_path, d.expert_memory), (None, None));
    // A number of bytes is a size too, and what is neither text nor a size is left to the load
    // to refuse.
    let memory = |v: Value| LoadOptions::from_json(Some(&json!({ "expertMemory": v }))).expert_memory;
    assert_eq!([memory(json!(4096)), memory(json!(true)), memory(json!(null))], [Some("4096".into()), Some("true".into()), None]);
    let none = LoadOptions::from_json(Some(&json!({ "modelPath": null })));
    assert_eq!(none.model_path, None);
}

#[test]
fn regression_load_options_parse_prefix_budget_and_kv_dtype() {
    let o = LoadOptions::from_json(Some(&json!({
        "kvBudgetBytes": 1024, "prefixCacheBudgetBytes": 4096, "kvDtype": "f32"
    })));
    assert_eq!(o.kv_budget_bytes, Some(1024));
    assert_eq!(o.prefix_cache_bytes, Some(4096));
    assert_eq!(o.kv_dtype, Some(KvDtype::F32));
    assert_eq!(o.prefix_cache_bytes(), 4096);
    // 0 disables the prefix cache; it is not "unset".
    let off = LoadOptions::from_json(Some(&json!({ "prefixCacheBudgetBytes": 0, "kvDtype": "bf16" })));
    assert_eq!(off.prefix_cache_bytes(), 0);
    assert_eq!(off.kv_dtype, None, "an unknown dtype is ignored");
    let q8 = LoadOptions::from_json(Some(&json!({ "kvDtype": "q8_0" })));
    assert_eq!(q8.kv_dtype, Some(KvDtype::Q8_0));
    assert_eq!(q8.cpu_kv_dtype(), DType::Q8_0);
    assert!(q8.resolve_kv_f16(true), "q8_0 keeps the GPU adapter's choice");
    // Absent = the documented default.
    let d = LoadOptions::from_json(None);
    assert_eq!(d.prefix_cache_bytes(), DEFAULT_PREFIX_CACHE_BYTES as usize);
}

#[test]
fn regression_load_options_parse_kv_page_tokens() {
    let page = |v: Value| LoadOptions::from_json(Some(&json!({ "kvPageTokens": v }))).kv_page_tokens;
    assert_eq!(page(json!(64)), 64);
    assert_eq!(page(json!(0)), 0);
    assert_eq!(page(json!(-5)), 0, "negative = default");
    assert_eq!(page(json!("big")), 0, "not a number = default");
    assert_eq!(LoadOptions::from_json(None).kv_page_tokens, 0, "absent = whole snapshots");
    let o = LoadOptions::from_json(Some(&json!({ "kvPageTokens": 16, "prefixCacheBudgetBytes": 4096 })));
    assert_eq!(o.prefix_cache().page_tokens(), 16);
    assert_eq!(LoadOptions::default().prefix_cache().page_tokens(), 0);
}

#[test]
fn regression_load_options_parse_a_draft_model_and_the_draft_loads_without_a_prefix_cache() {
    let o = LoadOptions::from_json(Some(&json!({
        "draftModel": { "totalBytes": 2048 }, "prefixCacheBudgetBytes": 4096, "kvPageTokens": 16
    })));
    assert_eq!(o.draft_model, Some(DraftSpec { total_bytes: 2048.0 }));
    assert_eq!(LoadOptions::from_json(None).draft_model, None, "absent = no draft");
    let d = o.for_draft();
    assert_eq!((d.prefix_cache_bytes(), d.kv_page_tokens, d.draft_model), (0, 0, None));
    assert_eq!(d.kv_budget_bytes, o.kv_budget_bytes, "the draft shares the KV settings");
}

#[test]
fn regression_kv_dtype_overrides_the_adapter_and_f16_falls_back_to_f32() {
    let with = |d| LoadOptions { kv_dtype: d, ..LoadOptions::default() };
    assert!(with(None).resolve_kv_f16(true));
    assert!(!with(None).resolve_kv_f16(false));
    assert!(!with(Some(KvDtype::F32)).resolve_kv_f16(true), "f32 overrides an f16 adapter");
    assert!(with(Some(KvDtype::F16)).resolve_kv_f16(true));
    assert!(!with(Some(KvDtype::F16)).resolve_kv_f16(false), "unsupported f16 falls back to f32");
}
