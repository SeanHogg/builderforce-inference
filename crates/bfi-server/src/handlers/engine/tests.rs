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
