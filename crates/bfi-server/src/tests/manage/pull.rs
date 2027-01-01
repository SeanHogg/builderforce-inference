//! Pulls: what they answer, stream and store.

use std::sync::mpsc;

use axum::http::StatusCode;
use serde_json::{json, Value};

use super::fixture::{hf_fixture, partials_in, toy_gguf, writes_cfg, Served};
use crate::test_support::{body_json, body_text, read, request as send};
use crate::{router, AppState};

/// The lines of an NDJSON body, each parsed.
fn ndjson(text: &str) -> Vec<Value> {
    text.lines().map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{l}: {e}"))).collect()
}

#[tokio::test]
async fn pull_streams_real_progress_and_publishes_the_model() {
    let bytes = toy_gguf();
    let total = bytes.len() as u64;
    let fixture = hf_fixture(vec![Served::honest("toy.gguf", bytes.clone())], None);
    let store = tempfile::tempdir().unwrap();
    let app = router(AppState::new(writes_cfg(store.path(), &fixture.url)));

    let res = send(app.clone(), "POST", "/api/pull", r#"{"model":"org/toy"}"#, Some("k")).await;
    let ctype = res.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    assert_eq!(res.status(), StatusCode::OK);
    assert!(ctype.starts_with("application/x-ndjson"), "{ctype}");
    let events = ndjson(&body_text(res).await);
    assert_eq!(events[0], json!({ "status": "pulling manifest" }), "{events:?}");
    let last = events.last().unwrap();
    assert_eq!(last["status"], "success", "{events:?}");
    assert_eq!(last["total"], total);
    assert_eq!(last["completed"], total, "real totals, nothing scripted");
    assert_eq!(last["verified"], true, "every byte was hashed against the listing's sha256");
    let downloads: Vec<&Value> = events.iter().filter(|e| e["status"].as_str().is_some_and(|s| s.starts_with("downloading"))).collect();
    let completed: Vec<u64> = downloads.iter().map(|e| e["completed"].as_u64().unwrap()).collect();
    assert!(completed.is_sorted() && completed.last() == Some(&total), "up to the whole file: {events:?}");

    let pulled = store.path().join("org--toy").join("resolve").join("main").join("toy.gguf");
    assert_eq!(std::fs::read(&pulled).unwrap(), bytes, "the pulled bytes are the fixture's");
    let (status, v) = body_json(send(app, "GET", "/api/tags", "", Some("k")).await).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["models"].as_array().unwrap().len(), 1, "{v}");
    assert_eq!(v["models"][0]["name"], "toy", "{v}");
}

#[tokio::test]
async fn pull_without_stream_is_success_json_and_without_a_digest_never_claims_verified() {
    let bytes = toy_gguf();
    let store = tempfile::tempdir().unwrap();
    // First the honest file, then (in a store of its own) one the Hub knows no digest of.
    let fixture = hf_fixture(vec![Served::honest("toy.gguf", bytes.clone())], None);
    let app = router(AppState::new(writes_cfg(store.path(), &fixture.url)));
    let res = send(app, "POST", "/api/pull", r#"{"model":"org/toy","stream":false}"#, Some("k")).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v, json!({ "status": "success", "verified": true }), "{v}");

    let no_digest = hf_fixture(vec![Served { path: "toy.gguf".into(), bytes, sha256: None }], None);
    let store2 = tempfile::tempdir().unwrap();
    let app = router(AppState::new(writes_cfg(store2.path(), &no_digest.url)));
    let res = send(app, "POST", "/api/pull", r#"{"model":"org/toy","stream":false}"#, Some("k")).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    // The size was checked; the bytes carry no trusted digest, and the answer says so.
    assert_eq!(v, json!({ "status": "success", "verified": false }), "{v}");
}

#[tokio::test]
async fn pull_with_a_wrong_digest_is_502_and_publishes_nothing_streamed_or_not() {
    let wrong = "0".repeat(64);
    for stream in ["false", "true"] {
        let fixture = hf_fixture(vec![Served { path: "toy.gguf".into(), bytes: toy_gguf(), sha256: Some(wrong.clone()) }], None);
        let store = tempfile::tempdir().unwrap();
        let app = router(AppState::new(writes_cfg(store.path(), &fixture.url)));
        let body = format!(r#"{{"model":"org/toy","stream":{stream}}}"#);
        let res = send(app, "POST", "/api/pull", &body, Some("k")).await;
        let (status, text) = read(res).await;
        if stream == "false" {
            assert_eq!(status, StatusCode::BAD_GATEWAY, "{text}");
            let v: Value = serde_json::from_str(&text).unwrap();
            assert!(v["error"].as_str().unwrap().contains("sha256 mismatch"), "{v}");
        } else {
            assert_eq!(status, StatusCode::OK, "the failure is a stream event: {text}");
            let events = ndjson(&text);
            let last = events.last().unwrap();
            assert!(last["error"].as_str().is_some_and(|e| e.contains("sha256 mismatch")), "{events:?}");
            assert!(events.iter().all(|e| e["status"] != "success"), "never a success: {events:?}");
        }
        assert!(crate::handlers::installed_in(store.path()).is_empty(), "nothing published");
        let dest = store.path().join("org--toy").join("resolve").join("main").join("toy.gguf");
        assert!(!dest.exists(), "the corrupt bytes were removed, never renamed");
        let main = dest.parent().unwrap();
        assert!(partials_in(main).is_empty(), "the corrupt partial is removed; the lock file may stay");
    }
}

#[tokio::test]
async fn pull_of_a_repo_without_a_matching_gguf_is_404() {
    let fixture = hf_fixture(vec![Served::honest("README.md", b"no models here".to_vec())], None);
    let store = tempfile::tempdir().unwrap();
    let app = router(AppState::new(writes_cfg(store.path(), &fixture.url)));
    let res = send(app, "POST", "/api/pull", r#"{"model":"org/toy","stream":false}"#, Some("k")).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{v}");
    assert!(v["error"].as_str().unwrap().contains("no GGUF matching"), "{v}");
}

#[tokio::test]
async fn regression_pull_of_a_repo_the_hub_does_not_have_is_404() {
    // regression: a mistyped repo was a 502, the Hub's fault.
    let fixture = hf_fixture(vec![Served::honest("toy.gguf", toy_gguf())], None);
    let store = tempfile::tempdir().unwrap();
    let app = router(AppState::new(writes_cfg(store.path(), &fixture.url)));
    let res = send(app, "POST", "/api/pull", r#"{"model":"org/no-such-repo","stream":false}"#, Some("k")).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{v}");
    assert!(v["error"].as_str().unwrap().contains("org/no-such-repo"), "{v}");
}

#[tokio::test]
async fn pull_requires_a_name_and_refuses_a_path() {
    let store = tempfile::tempdir().unwrap();
    let app = router(AppState::new(writes_cfg(store.path(), "http://127.0.0.1:1/never-asked")));
    for body in [r#"{}"#, r#"{"model":""}"#, r#"{"name":""}"#] {
        let res = send(app.clone(), "POST", "/api/pull", body, Some("k")).await;
        assert_eq!(res.status(), StatusCode::BAD_REQUEST, "{body}");
        let res = send(app.clone(), "DELETE", "/api/delete", body, Some("k")).await;
        assert_eq!(res.status(), StatusCode::BAD_REQUEST, "{body}");
    }
    let res = send(app, "POST", "/api/pull", r#"{"model":"/tmp/x.gguf"}"#, Some("k")).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert!(v["error"].as_str().unwrap().contains("repo[:quant]"), "{v}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_second_write_is_a_409_while_a_pull_runs_and_neither_disturbs_it() {
    let bytes = toy_gguf();
    let (arrived_tx, arrived_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let fixture = hf_fixture(vec![Served::honest("toy.gguf", bytes)], Some((arrived_tx, release_rx)));
    let store = tempfile::tempdir().unwrap();
    let app = router(AppState::new(writes_cfg(store.path(), &fixture.url)));

    let first = tokio::spawn({
        let app = app.clone();
        async move {
            let res = send(app, "POST", "/api/pull", r#"{"model":"org/toy","stream":false}"#, Some("k")).await;
            read(res).await
        }
    });
    arrived_rx.recv().expect("the pull's download began");
    let res = send(app.clone(), "DELETE", "/api/delete", r#"{"model":"toy"}"#, Some("k")).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::CONFLICT, "{v}");
    let res = send(app, "POST", "/api/pull", r#"{"model":"org/other","stream":false}"#, Some("k")).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::CONFLICT, "a second pull too: {v}");
    release_tx.send(()).unwrap();
    let (status, text) = first.await.unwrap();
    assert_eq!(status, StatusCode::OK, "the first pull finished, undisturbed: {text}");
    assert!(store.path().join("org--toy").join("resolve").join("main").join("toy.gguf").exists());
}

/// regression: `org\..\evil` passed the path check (a backslash is no separator on Linux) and
/// would have been a store folder joined onto the models root on Windows; `C:x/y` still did,
/// and a `%2e%2e`, `?` or `#` changed what was asked of the Hub. `tenant/foo` was downloaded,
/// and then no name found it.
#[tokio::test]
async fn regression_pull_takes_a_repo_id_and_nothing_that_only_looks_like_one() {
    let store = tempfile::tempdir().unwrap();
    let app = router(AppState::new(writes_cfg(store.path(), "http://127.0.0.1:1/never-asked")));
    for name in [r"org\..\evil", "org/../evil", "org/..", "C:x/y", "org/%2e%2e", "org/m?x", "org/m#x", "toy", "a/b/c", "org/", "tenant/foo", "Tenant/foo:Q4"] {
        let body = json!({ "model": name }).to_string();
        let (status, v) = body_json(send(app.clone(), "POST", "/api/pull", &body, Some("k")).await).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{name}: {v}");
        assert!(v["error"].as_str().unwrap().contains("repo[:quant]"), "{name}: {v}");
    }
    assert!(std::fs::read_dir(store.path()).unwrap().next().is_none(), "nothing was resolved or stored");
}

#[tokio::test]
async fn regression_an_alias_is_read_from_the_store_the_server_serves() {
    // regression: aliases came from the default store, whatever store the server was given.
    let fixture = hf_fixture(vec![Served::honest("toy.gguf", toy_gguf())], None);
    let store = tempfile::tempdir().unwrap();
    std::fs::write(store.path().join("aliases.toml"), "[aliases]\ntiny = \"org/toy\"\n").unwrap();
    let app = router(AppState::new(writes_cfg(store.path(), &fixture.url)));
    let (status, v) = body_json(send(app, "POST", "/api/pull", r#"{"model":"tiny","stream":false}"#, Some("k")).await).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(store.path().join("org--toy/resolve/main/toy.gguf").exists());
}
