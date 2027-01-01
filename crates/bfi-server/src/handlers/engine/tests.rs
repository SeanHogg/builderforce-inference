use std::sync::atomic::Ordering;

use bfi_runtime::Experts;

use super::*;
use crate::engine_port::scripted::{Pause, Scripted};
use crate::test_support::{engine_freed, serving_engine, PATIENCE};
use crate::ServerConfig;

#[test]
fn a_generation_runs_while_its_request_lives_and_stops_once_it_is_dropped() {
    let (hang_up, gone) = HangUp::new();
    assert!(gone.flow().is_continue());
    assert!(gone.flow().is_continue(), "and at every report after it");
    assert!(!gone.is_set());
    drop(hang_up); // axum drops the handler future when the client goes away
    assert!(gone.flow().is_break());
}

/// Start `request` on a server whose model "m" is `engine`, paused after `after` pieces
/// (texts); once it pauses, drop the request (its client hangs up: axum drops the handler
/// future), let the engine go on, and wait until it frees the engine.
async fn hang_up_at_pause<F>(engine: Scripted, after: usize, request: impl FnOnce(AppState) -> F)
where
    F: std::future::Future<Output = bool> + Send + 'static,
{
    let (pause, paused_rx, resume) = Pause::after(after);
    let state = serving_engine(Scripted { pause: Some(pause), ..engine });
    let task = tokio::spawn(request(state.clone()));
    tokio::task::spawn_blocking(move || paused_rx.recv_timeout(PATIENCE).expect("the engine reaches its pause"))
        .await
        .unwrap();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled(), "the request future is dropped");
    resume.send(()).unwrap();
    engine_freed(&state).await;
}

async fn generating(state: AppState) -> bool {
    generate(&state, "", Prompt::Raw("x".into()), SampleParams::default()).await.is_ok()
}

/// 10,000 pieces, and the counter of those made.
fn long_engine() -> (Scripted, Arc<std::sync::atomic::AtomicUsize>) {
    let engine = Scripted { pieces: vec!["t".into(); 10_000], ..Scripted::default() };
    let made = Arc::clone(&engine.made);
    (engine, made)
}

#[tokio::test(flavor = "multi_thread")]
async fn regression_a_dropped_request_stops_its_generation() {
    let (engine, made) = long_engine();
    hang_up_at_pause(engine, 3, generating).await;
    let made = made.load(Ordering::SeqCst);
    assert!(made < 10_000, "stopped at a token after the drop: {made}");
    assert_eq!(made, 4, "the first piece after the drop is the last");
}

#[tokio::test(flavor = "multi_thread")]
async fn regression_a_request_dropped_during_its_prefill_decodes_nothing() {
    let (engine, made) = long_engine();
    hang_up_at_pause(engine, 0, generating).await; // paused before the prompt is reported
    assert_eq!(made.load(Ordering::SeqCst), 0, "a Break on the prompt event decodes nothing");
}

#[tokio::test(flavor = "multi_thread")]
async fn regression_an_embeddings_request_whose_client_is_gone_does_no_work() {
    let engine = Scripted::default();
    let embedded = Arc::clone(&engine.embedded);
    let texts = vec!["one two".to_string(), "three".to_string(), "four".to_string()];
    hang_up_at_pause(engine, 1, |s| async move { embed_texts(&s, String::new(), texts).await.is_ok() }).await;
    assert_eq!(embedded.load(Ordering::SeqCst), 1, "no text is embedded after the client left");
}

#[test]
fn regression_a_request_whose_client_is_gone_does_no_prefill() {
    let engine = Scripted::saying(&["a"], 3);
    let runs = Arc::clone(&engine.runs);
    let state = serving_engine(engine);
    let res = with_loaded(&state, "", || true, |_| -> Result<(), ApiError> { panic!("nothing runs for a client that left") });
    assert!(matches!(res, Err(ApiError::ClientGone)));
    assert_eq!(runs.load(Ordering::SeqCst), 0, "no generation, so no prefill");

    // Nor is a model loaded for it.
    let unloaded = AppState::new(ServerConfig { model_path: Some("does-not-exist.gguf".into()), ..ServerConfig::default() });
    assert!(matches!(with_loaded(&unloaded, "", || true, |_| Ok(())), Err(ApiError::ClientGone)));
    assert!(matches!(with_loaded(&unloaded, "", || false, |_| Ok(())), Err(ApiError::NoModel)));
}

#[test]
fn a_request_for_the_loaded_model_never_resolves_it_in_the_store_again() {
    // The loaded model is in no store, so a request that scanned for it would get NoModel.
    let name = "loaded_bfi_no_scan_test";
    let state = AppState::new(ServerConfig::default());
    crate::test_support::install(&state, name, Scripted::saying(&["a"], 3));
    for asked in [name, "", name] {
        assert!(with_loaded(&state, asked, || false, |loaded| {
            assert_eq!(loaded.name, name);
            Ok(())
        }).is_ok(), "{asked:?}");
    }
    assert!(matches!(with_loaded(&state, "another_bfi_no_scan_test", || false, |_| Ok(())), Err(ApiError::NoModel)));
}

#[test]
fn a_held_model_goes_by_the_memory_rule_of_the_runtime() {
    use bfi_gguf::{writer::write_gguf, MetaValue};
    // The header of a model without experts, and no weights: it asks for room, and does not load.
    let store = tempfile::tempdir().unwrap();
    let sizes = [
        ("block_count", 1),
        ("embedding_length", 32),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 16),
        ("feed_forward_length", 16),
        ("context_length", 64),
    ];
    let mut meta: std::collections::BTreeMap<_, _> = sizes.map(|(key, v)| (format!("qwen3.{key}"), MetaValue::U32(v))).into();
    meta.insert("general.architecture".into(), MetaValue::String("qwen3".into()));
    std::fs::create_dir_all(store.path().join("org--m")).unwrap();
    std::fs::write(store.path().join("org--m").join("dense.gguf"), write_gguf(&meta, &[]).unwrap()).unwrap();
    let resolve = |name: &str, options: &EngineOptions| resolve_in_at(&scan_store(store.path()).unwrap(), store.path(), name, options);

    let paged = Experts::Paged { file_bytes: 4000, memory_bytes: 4000, stats: Arc::default() };
    for (experts, left) in [(Some(paged), None), (None, Some("held"))] {
        // A prefix cache larger than any machine: the new model never fits beside the held one.
        let engine = EngineOptions { prefix_cache_bytes: 1 << 60, ..EngineOptions::default() };
        let state = AppState::new(ServerConfig { engine, ..ServerConfig::default() });
        crate::test_support::install(&state, "held", Scripted { experts, ..Scripted::saying(&["a"], 1) });
        let mut slot = state.inner.engine.lock();
        assert!(matches!(ensure_loaded_from(&mut slot, &state.inner, "dense", resolve), Err(ApiError::NoModel)));
        assert_eq!(slot.as_ref().map(|loaded| loaded.name.as_str()), left, "only one that pages makes room");
        assert_eq!(state.inner.made_room.lock().is_some(), left.is_none());
    }
}

#[test]
fn regression_a_refused_adapter_is_a_422_adapter_refused_not_no_model() {
    let refusal = LoraError::ArchitectureMismatch { adapter: "qwen35".into(), base: "qwen3".into() };
    let e = anyhow::Error::from(refusal).context("load tenant/l1");
    let api = load_error(std::path::Path::new("base.gguf"), &e);
    assert!(matches!(&api, ApiError::AdapterRefused(_)));
    assert_eq!(
        api.message(),
        "adapter_refused: adapter_architecture_mismatch: adapter is for architecture 'qwen35', the base is 'qwen3'"
    );
    assert_eq!(api.into_response().status(), StatusCode::UNPROCESSABLE_ENTITY);
    // Any other load failure keeps its answer.
    let other = load_error(std::path::Path::new("x.gguf"), &anyhow::anyhow!("no such file"));
    assert!(matches!(other, ApiError::NoModel));
}

#[test]
fn regression_a_model_that_does_not_fit_in_memory_says_what_it_needs() {
    // regression: the client read "no model loaded", and only the log had the reason.
    let e = anyhow::Error::from(MemoryRefusal::NotEvenPaged { needs: 3 << 30, may_take: 1 << 30 }).context("load moe");
    let api = load_error(Path::new("moe.gguf"), &e);
    let said = api.message();
    assert!(said.starts_with("cpu_memory_exceeded: the model does not fit"), "{said}");
    assert!(said.contains("needs 3.00 GiB, and it may take 1.00 GiB now"), "{said}");
    assert_eq!(api.into_response().status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[test]
fn regression_a_tenant_model_whose_base_is_missing_is_a_503_leading_with_adapter_base_missing() {
    let missing = LoraError::BaseMissing("tenant/b1".into());
    let refused = |reason: String| StoreScan {
        models: Vec::new(),
        refused: vec![StoreRefusal { path: "store/tenant/l1".into(), reason, model: Some("tenant/l1".into()) }],
    };
    let api = resolve_in(&refused(missing.to_string()), "tenant/l1", &EngineOptions::default()).expect_err("refused");
    assert!(matches!(&api, ApiError::BaseMissing(_)));
    // The leading code is what `bfiErrors.ts` reads (`/^([a-z_]+):/`): base missing → 503 and
    // a download offer; an `adapter_refused:` prefix would make it a 422 and hide the offer.
    assert!(api.message().starts_with("adapter_base_missing: "), "{}", api.message());
    // regression: exactly the code and the base ref, no trailer (a UI takes the rest as the ref).
    assert_eq!(api.message(), "adapter_base_missing: tenant/b1");
    assert_eq!(api.into_response().status(), StatusCode::SERVICE_UNAVAILABLE, "a download away");
    // Any other store refusal keeps its answer, and the artifact directory is never loaded.
    let other = resolve_in(&refused("format evermind is not served by bfi".into()), "tenant/l1", &EngineOptions::default());
    assert!(matches!(other, Err(ApiError::NoModel)));
}

#[test]
fn regression_an_unknown_tenant_name_is_a_404_never_a_file_load() {
    let scan = StoreScan::default();
    let resolve = |name: &str| resolve_in(&scan, name, &EngineOptions::default());
    // regression: `NotFound(path)` was loaded, so a file inside an artifact (a partial
    // download, or one the store refused) loaded by its path.
    for name in ["tenant/art_x/model.gguf", "tenant/art_x", "tenant", "Tenant/art_x/model.gguf", "TENANT/art_x"] {
        let Err(api) = resolve(name) else { panic!("{name} resolved") };
        assert!(matches!(&api, ApiError::NotFound(_)), "{name}: {}", api.message());
        assert_eq!(api.into_response().status(), StatusCode::NOT_FOUND, "{name}");
    }
    #[cfg(windows)]
    assert!(matches!(resolve("tenant\\art_x\\model.gguf"), Err(ApiError::NotFound(_))));
    // regression (MED-2): Windows drops a trailing dot or space from a name, so `tenant.` and
    // `tenant ` open `tenant/`; they got past the first-segment check as plain store names.
    for name in ["tenant./x", "tenant /x", "Tenant../art_x/model.gguf", "TENANT. /art_x"] {
        let Err(api) = resolve(name) else { panic!("{name} resolved") };
        assert!(matches!(&api, ApiError::NotFound(_)), "{name}: {}", api.message());
        assert_eq!(api.into_response().status(), StatusCode::NOT_FOUND, "{name}");
    }
    #[cfg(windows)]
    assert!(matches!(resolve("tenant.\\art_x\\model.gguf"), Err(ApiError::NotFound(_))));
}

#[test]
fn regression_a_request_name_never_resolves_against_the_working_directory() {
    // regression (MED-1): `Cargo.toml` exists in the test's working directory, and the
    // server's resolution checked the working directory first, so it loaded it.
    let store = tempfile::tempdir().unwrap();
    let scan = StoreScan::default();
    let Err(api) = resolve_in_at(&scan, store.path(), "Cargo.toml", &EngineOptions::default()) else { panic!("Cargo.toml resolved") };
    assert!(matches!(api, ApiError::NoModel), "{}", api.message());
    // A file in the store still resolves, by its store name.
    let file = store.path().join("org--m").join("Q4.gguf");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, b"GGUF").unwrap();
    let (path, _, _) = resolve_in_at(&scan, store.path(), "org--m/Q4.gguf", &EngineOptions::default()).expect("in the store");
    // The canonical path that was checked (a temp dir may sit under a symlink, as on macOS).
    assert_eq!(path, bf_home::canonicalize(&file).unwrap());
}

#[cfg(unix)]
#[test]
fn regression_a_symlinked_subfolder_out_of_the_store_never_resolves() {
    let root = tempfile::tempdir().unwrap();
    let (store, outside) = (root.path().join("store"), root.path().join("outside"));
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("m.gguf"), b"GGUF").unwrap();
    std::os::unix::fs::symlink(&outside, store.join("sub")).unwrap();
    let scan = StoreScan::default();
    let Err(api) = resolve_in_at(&scan, &store, "sub/m.gguf", &EngineOptions::default()) else { panic!("sub/m.gguf resolved") };
    assert!(matches!(api, ApiError::NoModel), "{}", api.message());
}

#[cfg(unix)]
#[test]
fn regression_a_linked_tenant_root_serves_its_models_by_name_only() {
    let root = tempfile::tempdir().unwrap();
    let (store, real) = (root.path().join("store"), root.path().join("tenants"));
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(real.join("x")).unwrap();
    std::fs::write(real.join("x").join("model.gguf"), b"GGUF").unwrap();
    let manifest = serde_json::json!({
        "id": "x", "tenantId": 42, "format": "gguf", "architecture": "qwen3", "license": "apache-2.0", "provenance": {},
        "files": [{ "path": "model.gguf", "sha256": "a".repeat(64), "bytes": 4 }]
    });
    std::fs::write(real.join("x").join("manifest.json"), manifest.to_string()).unwrap();
    std::os::unix::fs::symlink(&real, store.join("tenant")).unwrap();
    let scan = scan_store(&store).unwrap();
    assert!(resolve_in_at(&scan, &store, "tenant/x", &EngineOptions::default()).is_ok());
    let by_path = resolve_in_at(&scan, &store, "tenant/x/model.gguf", &EngineOptions::default());
    assert!(matches!(by_path, Err(ApiError::NotFound(_))), "never by its path");
}

#[test]
fn regression_a_request_model_name_never_escapes_the_store_as_a_path() {
    let scan = StoreScan::default();
    let resolve = |name: &str| resolve_in(&scan, name, &EngineOptions::default());
    // regression: each was handed to `model_path`, which loads any existing file by path.
    let absolute = if cfg!(windows) { "C:\\Windows\\win.ini" } else { "/etc/hostname" };
    for name in [absolute, "/abs/m.gguf", "../m.gguf", "a/../../m.gguf", "./tenant/art_x/model.gguf", "org/./m.gguf", "..\\m.gguf"] {
        let Err(api) = resolve(name) else { panic!("{name} resolved") };
        assert!(matches!(&api, ApiError::BadRequest(_)), "{name}: {}", api.message());
    }
    // A store name that resolves to nothing is "no model loaded" (logged), never loaded by
    // a path (MED-1: it was tried as one).
    assert!(matches!(resolve("ghost_bfi_request_name_test"), Err(ApiError::NoModel)));
}

#[test]
fn regression_the_serve_level_adapter_never_reaches_a_model_a_request_names() {
    let serve = EngineOptions { lora_adapter: Some(bfi_runtime::LoraDir::new("serve-lora")), prefix_cache_bytes: 7, ..EngineOptions::default() };
    let named = named_model_options(&serve);
    assert_eq!(named.lora_adapter, None, "the serve flag is for the served default model only");
    assert_eq!(named.prefix_cache_bytes, 7, "every other serve option still applies");
    let tenant = InstalledModel {
        name: "tenant/l1".into(),
        path: "base.gguf".into(),
        size: 0,
        provenance: None,
        adapter: Some(bfi_runtime::LoraDir::new("tenant-lora")),
    };
    assert_eq!(tenant.engine_options(&named).lora_adapter, tenant.adapter, "the tenant's own adapter");
}

#[test]
fn regression_a_failed_generation_leaves_the_load_time_for_the_next_one() {
    let mut loaded = Loaded { trace_id: None, name: "m".into(), engine: Box::new(Scripted::saying(&["a"], 3)), unreported_load_ms: 12.5, source: None, template_warning: Default::default() };
    let failed = loaded.timed(|_, _| -> anyhow::Result<()> { anyhow::bail!("boom") });
    assert!(matches!(failed, Err(ApiError::Generate(m)) if m == "boom"));
    assert_eq!(loaded.unreported_load_ms, 12.5, "not reported, so not dropped");
    let (_, usage) = loaded
        .timed(|engine, clock| {
            clock.mark_token();
            engine.generate_events("x", SampleParams::default(), &mut |_| ControlFlow::Continue(()))
        })
        .expect("a generation");
    assert_eq!(usage.timings.map(|t| t.load_ms), Some(12.5), "the next answer reports it");
    assert_eq!(loaded.unreported_load_ms, 0.0);
}

#[tokio::test]
async fn regression_a_generation_reports_the_engine_wait_and_the_prompt_split() {
    let state = serving_engine(Scripted { cached_prompt_tokens: 5, ..Scripted::saying(&["Hel", "lo"], 7) });
    let answer = generate(&state, "", Prompt::Raw("x".into()), SampleParams::default()).await.expect("a generation");
    let timings = answer.usage.timings.expect("timed");
    let queue_ms = timings.queue_ms.expect("the wait for the engine is measured, even at ~0");
    assert!(queue_ms >= 0.0, "{queue_ms}");
    assert_eq!(timings.forwarded_prompt_tokens, Some(2), "5 of 7 prompt tokens came from the prefix cache");
    assert_eq!(timings.run.prompt_tokens, 7, "forwarded + cached = promptTokens");
    assert!(timings.run.total_secs >= timings.run.decode_secs, "totalMs covers the whole call");
}

/// Long enough to measure, far short of PATIENCE.
const QUEUE_HOLD: std::time::Duration = std::time::Duration::from_millis(30);

#[tokio::test]
async fn regression_queue_ms_is_the_measured_wait_for_a_held_engine_never_a_default_0() {
    let state = serving_engine(Scripted::saying(&["Hel", "lo"], 7));
    // A helper thread holds the engine (no non-Send guard across an await) until told.
    let (holding, held_rx) = std::sync::mpsc::channel::<()>();
    let (release, release_rx) = std::sync::mpsc::channel::<()>();
    let holder = {
        let state = state.clone();
        std::thread::spawn(move || {
            let _guard = state.inner.engine.lock();
            holding.send(()).unwrap();
            let _ = release_rx.recv();
        })
    };
    held_rx.recv_timeout(PATIENCE).expect("the engine is held");
    let request = tokio::spawn({
        let state = state.clone();
        async move { generate(&state, "", Prompt::Raw("x".into()), SampleParams::default()).await }
    });
    // The request is parked on the held engine: keep it waiting a measurable while.
    tokio::time::sleep(QUEUE_HOLD).await;
    release.send(()).unwrap();
    let answer = request.await.expect("the request ran").expect("a generation");
    holder.join().unwrap();
    let timings = answer.usage.timings.expect("timed");
    let queue_ms = timings.queue_ms.expect("the wait for the engine is measured");
    assert!(queue_ms > 0.0, "the request waited on a held engine: {queue_ms}");
    // The clock starts once the engine is held, so the queue is NOT part of totalMs: the
    // scripted engine answers in well under the hold, so its total is the smaller one.
    let total_ms = timings.run.total_secs * 1e3;
    assert!(total_ms < queue_ms, "queueMs is the wait before the call, separate from totalMs: queue {queue_ms}, total {total_ms}");
    let json = timings.json();
    assert!(json["queueMs"].as_f64().unwrap() > 0.0, "the served timings say so too: {json}");
    assert!(json["totalMs"].as_f64().unwrap() < json["queueMs"].as_f64().unwrap(), "{json}");
}

#[test]
fn every_error_is_its_message_in_json_with_its_status() {
    for (e, status) in [
        (ApiError::BadRequest("model is required".into()), StatusCode::BAD_REQUEST),
        (ApiError::Forbidden("model writes are disabled".into()), StatusCode::FORBIDDEN),
        (ApiError::NotFound("model 'x' not found".into()), StatusCode::NOT_FOUND),
        (ApiError::Conflict("a model write is already running".into()), StatusCode::CONFLICT),
        (ApiError::Upstream("Hugging Face HTTP 404 for org/m".into()), StatusCode::BAD_GATEWAY),
        (ApiError::NoModel, StatusCode::SERVICE_UNAVAILABLE),
        (ApiError::Generate("boom".into()), StatusCode::INTERNAL_SERVER_ERROR),
        (ApiError::ClientGone, StatusCode::from_u16(499).unwrap()),
    ] {
        let msg = e.message();
        let res = e.into_response();
        assert_eq!(res.status(), status, "{msg}");
    }
    assert_eq!(ApiError::NoModel.message(), "no model loaded");
    assert_eq!(ApiError::from(anyhow::anyhow!("boom")).message(), "boom");
}
