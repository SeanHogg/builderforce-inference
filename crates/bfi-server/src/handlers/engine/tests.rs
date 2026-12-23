use std::sync::atomic::Ordering;
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant};

use super::*;
use crate::engine_port::scripted::{install, Scripted};
use crate::ServerConfig;

#[test]
fn a_generation_runs_while_its_request_lives_and_stops_once_it_is_dropped() {
    let (hang_up, gone) = HangUp::new();
    assert!(gone.flow().is_continue());
    assert!(!gone.is_set());
    drop(hang_up); // axum drops the handler future when the client goes away
    assert!(gone.flow().is_break());
}

#[tokio::test(flavor = "multi_thread")]
async fn regression_a_dropped_request_stops_its_generation() {
    let state = AppState::new(ServerConfig::default());
    let (entered, started) = mpsc::channel();
    let engine = Scripted {
        pieces: vec!["t".into(); 10_000],
        pace: Duration::from_millis(1),
        entered: Some(Mutex::new(entered)),
        ..Scripted::default()
    };
    let made = Arc::clone(&engine.made);
    install(&state, "m", engine);
    let s = state.clone();
    let task = tokio::spawn(async move { generate(&s, "", Prompt::Raw("x".into()), SampleParams::default()).await.is_ok() });
    tokio::task::spawn_blocking(move || started.recv_timeout(Duration::from_secs(10)).expect("the generation starts"))
        .await
        .unwrap();
    task.abort(); // the client hangs up: axum drops the handler future
    let deadline = Instant::now() + Duration::from_secs(10);
    while state.inner.engine.try_lock().is_none() {
        assert!(Instant::now() < deadline, "the generation must stop and free the engine");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let made = made.load(Ordering::SeqCst);
    assert!(made < 10_000, "stopped at a token after the drop: {made}");
}

#[test]
fn regression_a_request_whose_client_is_gone_does_no_prefill() {
    let state = AppState::new(ServerConfig::default());
    let engine = Scripted::saying(&["a"], 3);
    let runs = Arc::clone(&engine.runs);
    install(&state, "m", engine);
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
        (ApiError::NoModel, StatusCode::SERVICE_UNAVAILABLE),
        (ApiError::Generate("boom".into()), StatusCode::INTERNAL_SERVER_ERROR),
        (ApiError::ClientGone, StatusCode::from_u16(499).unwrap()),
    ] {
        let msg = e.message();
        let res = e.into_response();
        assert_eq!(res.status(), status, "{msg}");
    }
    assert_eq!(ApiError::NoModel.message(), "no model loaded");
}
