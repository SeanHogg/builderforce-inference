use axum::http::StatusCode;

use super::*;

fn plain_model() -> InstalledModel {
    InstalledModel {
        name: "Qwen3-0.6B-Q8_0".into(),
        path: "Qwen3-0.6B-Q8_0.gguf".into(),
        size: 10,
        provenance: None,
        adapter: None,
    }
}

fn tenant_adapter() -> InstalledModel {
    let manifest = bfi_runtime::manifest::ArtifactManifest::from_json(
        json!({
            "id": "art_lora1",
            "tenantId": 42,
            "format": "lora-adapter",
            "architecture": "qwen3",
            "adapterOf": "art_base1",
            "license": "apache-2.0",
            "provenance": { "jobId": "job_1" },
            "metrics": {
                "suite": "golden", "rows": 20, "metrics": { "exact": 0.5 },
                "scored": true, "engine": "bfi", "artifactDigest": "sha256:cd"
            }
        })
        .to_string()
        .as_bytes(),
    )
    .unwrap();
    InstalledModel {
        name: manifest.model_name(),
        provenance: Some(bfi_runtime::manifest::Provenance { manifest, dir: "tenant/art_lora2".into() }),
        ..plain_model()
    }
}

#[test]
fn v1_model_entry_plain_model_is_owned_by_bfi_without_provenance() {
    let v = v1_model_entry(&plain_model());
    assert_eq!(v["id"], "Qwen3-0.6B-Q8_0");
    assert_eq!(v["owned_by"], "bfi");
    assert!(v.get("provenance").is_none(), "{v}");
}

#[test]
fn v1_model_entry_tenant_artifact_carries_provenance() {
    let v = v1_model_entry(&tenant_adapter());
    assert_eq!(v["id"], "tenant/art_lora1");
    assert_eq!(v["owned_by"], "tenant");
    let p = &v["provenance"];
    assert_eq!(p["artifactId"], "art_lora1");
    assert_eq!(p["format"], "lora-adapter");
    assert_eq!(p["adapterOf"], "art_base1");
    assert_eq!(p["license"], "apache-2.0");
    assert_eq!(p["metrics"]["metrics"]["exact"], 0.5);
}

#[test]
fn api_tag_entry_details_is_provenance_for_tenant_only() {
    assert_eq!(api_tag_entry(&plain_model())["details"], json!({}));
    assert_eq!(api_tag_entry(&tenant_adapter())["details"]["artifactId"], "art_lora1");
}

/// The row of the scripted engine loaded as `name` with the window `n_ctx`.
fn ps_row(name: &str, n_ctx: usize) -> Value {
    ps_model_entry(&Published { name: name.into(), n_ctx, device: crate::engine_port::scripted::plain_report(), experts: None, vram_bytes: None })
}

#[test]
fn ps_model_entry_reports_context_length() {
    let v = ps_row("m", 32768);
    assert_eq!(v["name"], "m");
    assert_eq!(v["model"], "m");
    assert_eq!(v["context_length"], 32768);
}

fn header_with(meta: &[(&str, bfi_gguf::MetaValue)]) -> bfi_gguf::ModelHeader {
    bfi_gguf::ModelHeader {
        version: 3,
        alignment: 32,
        metadata: meta.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(),
        tensors: Vec::new(),
        tensor_data_offset: 0,
        index: Default::default(),
    }
}

#[test]
fn context_length_entry_reads_arch_key() {
    let h = header_with(&[
        ("general.architecture", bfi_gguf::MetaValue::String("qwen3".into())),
        ("qwen3.context_length", bfi_gguf::MetaValue::U32(32768)),
    ]);
    assert_eq!(context_length_entry(&h), Some(("qwen3.context_length".to_string(), 32768)));
}

#[test]
fn context_length_entry_none_when_key_missing() {
    let h = header_with(&[("general.architecture", bfi_gguf::MetaValue::String("qwen3".into()))]);
    assert_eq!(context_length_entry(&h), None);
}

/// The refusal `api_pull` / `api_delete` give `body`, as a response.
async fn refused(delete: bool, body: &str) -> axum::response::Response {
    let req = serde_json::from_str(body).unwrap();
    let e = if delete {
        api_delete(Json(req)).await.expect_err("delete refuses")
    } else {
        api_pull(Json(req)).await.expect_err("pull refuses")
    };
    assert!(matches!(&e, ApiError::NotImplemented(_)), "{body}: {}", e.message());
    assert!(e.message().contains("not implemented"), "{body}: {}", e.message());
    e.into_response()
}

#[tokio::test]
async fn api_pull_and_delete_are_501_json_errors() {
    // regression: a scripted NDJSON stream answered "success" and nothing was pulled.
    // The store stays untouched; that is proven against the real store wiring in
    // `crates/bfi-server/tests/pull_delete_refuse.rs`.
    for body in [r#"{"model":"x"}"#, r#"{"model":"x","stream":true}"#, r#"{"model":"x","stream":false}"#] {
        let res = refused(false, body).await;
        assert_eq!(res.status(), StatusCode::NOT_IMPLEMENTED, "{body}");
        let ctype = res.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        assert!(ctype.starts_with("application/json"), "the refusal precedes any NDJSON/SSE headers: {ctype}");
        let (status, v) = crate::test_support::body_json(res).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
        assert!(v["error"].as_str().unwrap().contains("pull of model 'x' is not implemented"), "{body}: {v}");
    }
    let (status, v) = crate::test_support::body_json(refused(true, r#"{"model":"x"}"#).await).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(v["error"].as_str().unwrap().contains("delete of model 'x' is not implemented"), "{v}");
}

#[tokio::test]
async fn api_pull_and_delete_still_require_a_model_name() {
    for body in [r#"{}"#, r#"{"model":""}"#, r#"{"name":""}"#] {
        let req = serde_json::from_str(body).unwrap();
        assert!(matches!(api_pull(Json(req)).await, Err(ApiError::BadRequest(_))), "{body}");
        let req = serde_json::from_str(body).unwrap();
        assert!(matches!(api_delete(Json(req)).await, Err(ApiError::BadRequest(_))), "{body}");
    }
}

/// `/api/ps` on `state`, as JSON.
async fn ps(state: &AppState) -> Value {
    let (status, body) = crate::test_support::get(state, "/api/ps").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    serde_json::from_str(&body).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn regression_api_ps_answers_while_a_generation_holds_the_engine() {
    let state = crate::test_support::serving(&["x"]);
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let holder = {
        let state = state.clone();
        std::thread::spawn(move || {
            let _engine = state.inner.engine.lock();
            held_tx.send(()).unwrap();
            let _ = release_rx.recv();
        })
    };
    held_rx.recv().unwrap();
    let answered = tokio::time::timeout(std::time::Duration::from_secs(2), ps(&state)).await;
    release_tx.send(()).unwrap();
    holder.join().unwrap();
    let v = answered.expect("/api/ps waited on the engine");
    assert_eq!(v["models"][0]["name"], "m", "{v}");
    assert_eq!(v["models"][0]["context_length"], 4096, "{v}");
}

#[tokio::test]
async fn regression_api_ps_reports_the_device_the_loaded_engine_runs_on() {
    // regression: the reply had no device, so `bfi ps` printed its own BFI_BACKEND.
    let v = ps(&crate::test_support::serving(&["x"])).await;
    assert_eq!(v["models"][0]["device"], crate::engine_port::scripted::DEVICE, "{v}");
}

#[tokio::test(flavor = "current_thread")]
async fn regression_the_model_lists_scan_on_the_blocking_pool() {
    // regression: this read the real store and proved only that the lists answered.
    // Hermetic now: the scan is injected, and it must run on another thread than the
    // one-worker runtime's (the test's own thread under `current_thread`).
    let runtime_thread = std::thread::current().id();
    let scanned_on = std::sync::Arc::new(std::sync::Mutex::new(None));
    let record = std::sync::Arc::clone(&scanned_on);
    let listed = scan_off_runtime(move || {
        *record.lock().unwrap() = Some(std::thread::current().id());
        vec![plain_model(), tenant_adapter()]
    })
    .await;
    let scan_thread = scanned_on.lock().unwrap().expect("the scan ran");
    assert_ne!(scan_thread, runtime_thread, "the scan ran on the blocking pool, off the runtime thread");
    let names: Vec<&str> = listed.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, vec!["Qwen3-0.6B-Q8_0", "tenant/art_lora1"], "what the scan found, unchanged");
}

#[tokio::test(flavor = "current_thread")]
async fn regression_api_show_scans_off_the_runtime_and_reads_the_window_of_a_large_header() {
    // regression: the header was read on the async worker, in a number of parses that
    // grew with its size (over 100 for a 5 MB vocabulary).
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    let meta = std::collections::BTreeMap::from([
        ("general.architecture".to_string(), bfi_gguf::MetaValue::String("qwen3".into())),
        ("qwen3.context_length".to_string(), bfi_gguf::MetaValue::U32(4096)),
        ("tokenizer.vocab".to_string(), bfi_gguf::MetaValue::String("v".repeat(200_000))),
    ]);
    std::fs::write(&path, bfi_gguf::writer::write_gguf(&meta, &[]).unwrap()).unwrap();
    let runtime_thread = std::thread::current().id();
    let scan = move || {
        assert_ne!(std::thread::current().id(), runtime_thread, "on the blocking pool");
        vec![InstalledModel { name: "m".into(), path, ..plain_model() }]
    };
    let res = show_of(scan, "m".into()).await.expect("shown");
    let (status, shown) = crate::test_support::body_json(res).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(shown["model_info"], json!({ "qwen3.context_length": 4096 }), "{shown}");
    let missing = show_of(Vec::new, "m".into()).await;
    assert!(matches!(missing, Err(ApiError::NotFound(_))));
    assert!(model_info(std::path::Path::new("no such file")).is_empty(), "logged, never a failed answer");
}

#[tokio::test]
async fn regression_the_model_lists_answer_for_a_real_store() {
    // regression: making the blocking-pool test hermetic dropped its check of the
    // handlers themselves. Both lists, over one temp store (injected: the process-wide
    // `BFI_MODELS_DIR` is never touched), list the same models.
    let store = tempfile::tempdir().unwrap();
    for file in ["a--b/Q4_bfi_lists_test.gguf", "c--d/Q8_bfi_lists_test.gguf"] {
        let path = store.path().join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"GGUF").unwrap();
    }
    let scan = |dir: std::path::PathBuf| move || super::super::engine::installed_in(&dir);
    let Json(v1) = v1_models_of(scan(store.path().to_path_buf())).await;
    let Json(tags) = api_tags_of(scan(store.path().to_path_buf())).await;
    assert_eq!(v1["object"], "list", "{v1}");
    let (data, models) = (v1["data"].as_array().expect("v1 data"), tags["models"].as_array().expect("tags models"));
    assert_eq!(data.len(), models.len(), "{v1} vs {tags}");
    assert_eq!(data.len(), 2, "the temp store's two models: {v1}");
}

#[tokio::test]
async fn regression_api_ps_reports_the_model_a_switch_loaded() {
    use crate::engine_port::scripted::Scripted;
    use crate::test_support::install;
    let state = AppState::new(crate::ServerConfig::default());
    assert_eq!(ps(&state).await["models"], json!([]), "nothing loaded yet");
    install(&state, "a", Scripted { n_ctx: 2048, ..Scripted::default() });
    install(&state, "b", Scripted { n_ctx: 8192, ..Scripted::default() });
    assert_eq!(ps(&state).await["models"], json!([ps_row("b", 8192)]));
}

#[tokio::test]
async fn api_ps_says_where_the_experts_of_the_loaded_model_are() {
    use crate::engine_port::scripted::Scripted;
    use crate::test_support::install;
    use bfi_runtime::{ExpertStats, Experts};
    let state = AppState::new(crate::ServerConfig::default());
    let experts = Experts::Paged { file_bytes: 4000, memory_bytes: 4000, stats: std::sync::Arc::new(ExpertStats::new(1000, 200)) };
    install(&state, "moe", Scripted { experts: Some(experts), ..Scripted::default() });
    let paged = json!({
        "memory": "paged", "fileBytes": 4000, "bytesPerToken": 200, "budgetBytes": 1000, "heldBytes": 0, "hitRate": null, "bytesRead": 0,
        "times": { "waitedNs": 0, "queuedNs": 0, "readNs": 0, "placedNs": 0, "jobs": 0, "readers": 0 }
    });
    assert_eq!(ps(&state).await["models"][0]["experts"], paged);

    install(&state, "dense", Scripted::default());
    assert!(ps(&state).await["models"][0].get("experts").is_none(), "a model without experts says nothing of them");
}
