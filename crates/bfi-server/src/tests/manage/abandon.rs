//! Pulls whose client leaves: they stop, publish nothing, and the next one goes on from there.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Duration;

use axum::http::StatusCode;
use http_body_util::BodyExt;

use super::fixture::{hf_fixture_trickling, partials_in, toy_gguf, writes_cfg, Fixture, Served, Trickle};
use crate::test_support::{body_json, read, request as send};
use crate::{router, AppState};

/// Until the write permit is released — the abandoned pull's worker stopped — or never.
async fn wait_until_write_free(state: &AppState) {
    for _ in 0..1000 {
        if !state.inner.write_active.load(Ordering::Relaxed) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the abandoned pull never stopped");
}

/// A trickled `org/toy` pull against a fresh store: the fixture, the state, the first
/// half's length, and the channels that drive the download's two halves.
fn trickled_pull() -> (Fixture, tempfile::TempDir, AppState, Vec<u8>, mpsc::Receiver<()>, mpsc::Sender<()>) {
    let bytes = toy_gguf();
    let (sent_tx, sent_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let fixture = hf_fixture_trickling(vec![Served::honest("toy.gguf", bytes.clone())], Trickle { sent: sent_tx, go: go_rx });
    let store = tempfile::tempdir().unwrap();
    let state = AppState::new(writes_cfg(store.path(), &fixture.url));
    (fixture, store, state, bytes, sent_rx, go_tx)
}

/// What an abandoned pull must leave in `store`: no model, the partial of the bytes from
/// before the hang-up, nothing else published.
fn assert_abandoned(store: &Path, bytes: &[u8]) -> PathBuf {
    let main = store.join("org--toy").join("resolve").join("main");
    assert!(!main.join("toy.gguf").exists(), "never published");
    let partials = partials_in(&main);
    assert_eq!(partials.len(), 1, "{partials:?}");
    assert_eq!(std::fs::read(&partials[0]).unwrap(), bytes[..bytes.len() / 2], "only the bytes from before the hang-up stay, resumable");
    main
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_abandoned_pull_stops_keeps_a_resumable_partial_and_frees_the_next_write() {
    let (fixture, store, state, bytes, sent_rx, go_tx) = trickled_pull();
    let app = router(state.clone());

    // A non-streamed pull whose client hangs up in the middle of the download: the handler
    // future is dropped, and its guard cancels the download instead of detaching it.
    let pull = tokio::spawn({
        let app = app.clone();
        async move { read(send(app, "POST", "/api/pull", r#"{"model":"org/toy","stream":false}"#, Some("k")).await).await }
    });
    sent_rx.recv().expect("the download's first half was served");
    std::thread::sleep(Duration::from_millis(200)); // the worker took the first half
    pull.abort();
    tokio::time::sleep(Duration::from_millis(100)).await; // the abort dropped the guard
    go_tx.send(()).unwrap();

    wait_until_write_free(&state).await;
    let main = assert_abandoned(store.path(), &bytes);
    let (_, v) = body_json(send(app.clone(), "GET", "/api/tags", "", Some("k")).await).await;
    assert_eq!(v["models"].as_array().unwrap().len(), 0, "{v}");

    // The permit was released when the worker stopped: the next pull resumes and publishes.
    let (status, v) = body_json(send(app, "POST", "/api/pull", r#"{"model":"org/toy","stream":false}"#, Some("k")).await).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(std::fs::read(main.join("toy.gguf")).unwrap(), bytes);
    assert!(fixture.ranged() > 0, "the next pull resumed the partial, never started over");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_abandoned_stream_stops_the_pull_and_publishes_nothing() {
    let (fixture, store, state, bytes, sent_rx, go_tx) = trickled_pull();
    let app = router(state.clone());

    let res = send(app.clone(), "POST", "/api/pull", r#"{"model":"org/toy"}"#, Some("k")).await;
    assert_eq!(res.status(), StatusCode::OK);
    let mut body = res.into_body();
    let first = body.frame().await.expect("the stream is open").expect("a first frame");
    let line = String::from_utf8(first.into_data().unwrap().to_vec()).unwrap();
    assert!(line.contains("pulling manifest"), "{line}");

    sent_rx.recv().expect("the download's first half was served");
    std::thread::sleep(Duration::from_millis(200)); // the worker took the first half
    // The client is gone: dropping the body cancels the pull (its drop, not a timeout).
    drop(body);
    go_tx.send(()).unwrap();

    wait_until_write_free(&state).await;
    let main = assert_abandoned(store.path(), &bytes);

    // A later write runs — the permit left with the stopped worker — and resumes it.
    let (status, v) = body_json(send(app, "POST", "/api/pull", r#"{"model":"org/toy","stream":false}"#, Some("k")).await).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(std::fs::read(main.join("toy.gguf")).unwrap(), bytes);
    assert!(fixture.ranged() > 0, "the next pull resumed the partial, never started over");
}
