use std::sync::atomic::Ordering;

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
fn regression_a_tenant_model_whose_base_is_missing_is_a_503_leading_with_adapter_base_missing() {
    let missing = LoraError::BaseMissing("tenant/b1".into());
    let refused = |reason: String| StoreScan {
        models: Vec::new(),
        refused: vec![StoreRefusal { path: "store/tenant/l1".into(), reason, model: Some("tenant/l1".into()) }],
    };
    let api = resolve_in(&refused(missing.to_string()), "tenant/l1", &EngineOptions::default()).err().expect("refused");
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
    let mut loaded = Loaded { name: "m".into(), engine: Box::new(Scripted::saying(&["a"], 3)), unreported_load_ms: 12.5 };
    let failed = loaded.timed(|_, _| -> anyhow::Result<()> { anyhow::bail!("boom") });
    assert!(matches!(failed, Err(ApiError::Generate(m)) if m == "boom"));
    assert_eq!(loaded.unreported_load_ms, 12.5, "not reported, so not dropped");
    let (_, usage) = loaded
        .timed(|engine, clock| {
            clock.mark_token();
            engine.generate_events("x", SampleParams::default(), &mut |_| ControlFlow::Continue(()))
        })
        .ok()
        .expect("a generation");
    assert_eq!(usage.timings.map(|t| t.load_ms), Some(12.5), "the next answer reports it");
    assert_eq!(loaded.unreported_load_ms, 0.0);
}

#[test]
fn every_error_is_its_message_in_json_with_its_status() {
    for (e, status) in [
        (ApiError::BadRequest("model is required".into()), StatusCode::BAD_REQUEST),
        (ApiError::NotFound("model 'x' not found".into()), StatusCode::NOT_FOUND),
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
