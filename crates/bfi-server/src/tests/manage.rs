//! The management routes end to end over the router: a real pull against a tiny Hugging
//! Face fixture (the toy GGUF as its bytes), real deletes against a temp store, and the
//! whole lifecycle — pull, list, load, chat, unload, delete, absence — with the configured
//! `models_dir`/`hf_endpoint`, never the process-global env.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use axum::http::StatusCode;
use http_body_util::BodyExt;
use bfi_gguf::MetaValue;
use bfi_runtime::digest::{digest_reader, DigestAlg};
use serde_json::{json, Value};

use super::toy_model::{byte_level_letters, strings};
use super::*;
use crate::test_support::{body_json, body_text, read, request as send};

/// A file the fixture serves: its repo path, its bytes, and the sha256 the tree entry
/// claims (`None`: the Hub knows none).
struct Served {
    path: String,
    bytes: Vec<u8>,
    sha256: Option<String>,
}

impl Served {
    /// `path` with `bytes`, the tree entry carrying their real sha256.
    fn honest(path: &str, bytes: Vec<u8>) -> Self {
        let sha256 = digest_reader(&bytes[..], &DigestAlg::Sha256).unwrap().0;
        Self { path: path.into(), bytes, sha256: Some(sha256) }
    }
}

/// A tiny Hugging Face endpoint: the tree listing and the bytes of `files`, one request per
/// connection. `gate`, when given, is told when a download's bytes are asked for and waits
/// for the answer before serving them (a pull in flight, for the 409 test). `trickle`, when
/// given, serves a fresh download in two halves — the first, a signal, a wait for the
/// test's word, then the rest — so the test can abandon a pull in flight.
struct Fixture {
    url: String,
    /// How many downloads asked for a range (a resumed pull), so far.
    ranged: Arc<AtomicUsize>,
}

impl Fixture {
    fn ranged(&self) -> usize {
        self.ranged.load(Ordering::Relaxed)
    }
}

/// The two halves of a trickled download: `sent` is told once the first is out, `go`
/// releases the rest.
struct Trickle {
    sent: mpsc::Sender<()>,
    go: mpsc::Receiver<()>,
}

fn hf_fixture(files: Vec<Served>, gate: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>) -> Fixture {
    hf_fixture_with(files, gate, None)
}

fn hf_fixture_trickling(files: Vec<Served>, trickle: Trickle) -> Fixture {
    hf_fixture_with(files, None, Some(trickle))
}

fn hf_fixture_with(files: Vec<Served>, gate: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>, trickle: Option<Trickle>) -> Fixture {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let ranged = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&ranged);
    std::thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            handle(&files, gate.as_ref(), trickle.as_ref(), &seen, conn);
        }
    });
    Fixture { url, ranged }
}

fn handle(files: &[Served], gate: Option<&(mpsc::Sender<()>, mpsc::Receiver<()>)>, trickle: Option<&Trickle>, ranged: &AtomicUsize, mut conn: TcpStream) {
    let _ = conn.set_read_timeout(Some(Duration::from_secs(10)));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        let n = match conn.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        buf.extend_from_slice(&chunk[..n]);
        if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break at;
        }
        if buf.len() > 64 * 1024 {
            return;
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let target = head.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/");
    let range_from = head
        .lines()
        .find_map(|l| l.to_ascii_lowercase().strip_prefix("range:").map(str::trim).map(str::to_string))
        .and_then(|v| v.strip_prefix("bytes=").map(str::to_string))
        .and_then(|r| r.split('-').next().map(str::to_string))
        .and_then(|n| n.parse::<usize>().ok());
    if range_from.is_some() {
        ranged.fetch_add(1, Ordering::Relaxed);
    }

    if target.starts_with("/api/models/") && target.contains("/tree/") {
        let entries: Vec<Value> = files
            .iter()
            .map(|f| match &f.sha256 {
                Some(sha) => json!({ "type": "file", "path": f.path, "size": f.bytes.len(), "lfs": { "sha256": sha, "size": f.bytes.len() } }),
                None => json!({ "type": "file", "path": f.path, "size": f.bytes.len() }),
            })
            .collect();
        reply(&mut conn, "200 OK", "application/json", serde_json::to_string(&entries).unwrap().as_bytes());
        return;
    }
    let file = target.strip_prefix('/').and_then(|t| t.split("/resolve/main/").nth(1)).and_then(|path| files.iter().find(|f| f.path == path));
    match (file, gate) {
        (Some(f), _) => {
            if let Some((arrived, release)) = gate {
                let _ = arrived.send(());
                let _ = release.recv();
            }
            match range_from.filter(|from| *from > 0) {
                Some(from) => {
                    let body = &f.bytes[from..];
                    let head = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {from}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        f.bytes.len() - 1,
                        f.bytes.len(),
                        body.len()
                    );
                    let _ = conn.write_all(head.as_bytes());
                    let _ = conn.write_all(body);
                }
                None => match trickle {
                    Some(t) => {
                        let half = f.bytes.len() / 2;
                        let _ = conn.set_nodelay(true);
                        let head = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            f.bytes.len()
                        );
                        let _ = conn.write_all(head.as_bytes());
                        let _ = conn.write_all(&f.bytes[..half]);
                        let _ = conn.flush();
                        let _ = t.sent.send(());
                        let _ = t.go.recv();
                        let _ = conn.write_all(&f.bytes[half..]);
                    }
                    None => reply(&mut conn, "200 OK", "application/octet-stream", &f.bytes),
                },
            }
        }
        (None, _) => reply(&mut conn, "404 Not Found", "text/plain", b"no such file"),
    }
}

fn reply(conn: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let head = format!("HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    let _ = conn.write_all(head.as_bytes());
    let _ = conn.write_all(body);
}

/// The toy chat model's GGUF bytes, with an end marker after its byte-level vocabulary.
fn toy_gguf() -> Vec<u8> {
    let tokens = [byte_level_letters(), vec!["<|im_end|>".into()]].concat();
    let eos = MetaValue::U32(tokens.len() as u32 - 1);
    super::toy_model::bytes(&[("model", MetaValue::String("gpt2".into())), ("tokens", strings(tokens)), ("eos_token_id", eos)])
}

/// A config that allows writes against `store` and the endpoint at `url`.
fn writes_cfg(store: &Path, url: &str) -> ServerConfig {
    ServerConfig {
        api_key: Some("k".into()),
        allow_model_writes: true,
        models_dir: Some(store.to_path_buf()),
        hf_endpoint: Some(url.into()),
        ..ServerConfig::default()
    }
}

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
    assert_eq!(downloads.len(), 1, "one file: {events:?}");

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

/// A temp store with two plain models of one name, a tenant base and its adapter.
fn store_with_models() -> tempfile::TempDir {
    let store = tempfile::tempdir().unwrap();
    for file in ["a--x/m.gguf", "b--y/m.gguf", "solo--s/alone.gguf"] {
        let path = store.path().join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"GGUF").unwrap();
    }
    let manifest = |id: &str, format: &str, extra: &str| {
        format!(r#"{{"id":"{id}","tenantId":1,"format":"{format}","architecture":"qwen3","license":"mit"{extra}}}"#)
    };
    let gguf_files = r#","files":[{"path":"model.gguf","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":4}]"#;
    let adapter_files = r#","adapterOf":"b1","files":[{"path":"adapter_config.json","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":7},{"path":"adapter_model.safetensors","sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","bytes":1}]"#;
    for (id, format, extra, files) in [
        ("b1", "gguf", gguf_files, vec![("model.gguf", &b"GGUF"[..])]),
        ("l1", "lora-adapter", adapter_files, vec![("adapter_config.json", br#"{"r":8}"#), ("adapter_model.safetensors", b"x")]),
    ] {
        let art = store.path().join("tenant").join(id);
        std::fs::create_dir_all(&art).unwrap();
        std::fs::write(art.join("manifest.json"), manifest(id, format, extra)).unwrap();
        for (file, bytes) in files {
            std::fs::write(art.join(file), bytes).unwrap();
        }
    }
    store
}

async fn delete(app: axum::Router, name: &str) -> (StatusCode, Value) {
    body_json(send(app, "DELETE", "/api/delete", &json!({ "model": name }).to_string(), Some("k")).await).await
}

#[tokio::test]
async fn delete_maps_missing_ambiguous_base_adapter_and_success() {
    let store = store_with_models();
    let app = router(AppState::new(writes_cfg(store.path(), "http://127.0.0.1:1/never-asked")));

    let (status, v) = delete(app.clone(), "ghost").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{v}");

    let (status, v) = delete(app.clone(), "m").await;
    assert_eq!(status, StatusCode::CONFLICT, "two models are named m: {v}");
    assert!(store.path().join("a--x/m.gguf").exists() && store.path().join("b--y/m.gguf").exists(), "none is removed");

    let (status, v) = delete(app.clone(), "tenant/b1").await;
    assert_eq!(status, StatusCode::CONFLICT, "the base has an adapter over it: {v}");
    assert!(v["error"].as_str().unwrap().contains("tenant/l1"), "{v}");
    assert!(store.path().join("tenant/b1").exists(), "the base stays");

    let (status, v) = delete(app.clone(), "tenant/l1").await;
    assert_eq!(status, StatusCode::OK, "the adapter alone goes: {v}");
    assert!(!store.path().join("tenant/l1").exists());
    assert!(store.path().join("tenant/b1/model.gguf").exists(), "its base is intact");

    let (status, v) = delete(app.clone(), "alone").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(!store.path().join("solo--s/alone.gguf").exists());
    let mut names: Vec<String> = crate::handlers::installed_in(store.path()).iter().map(|m| m.name.clone()).collect();
    names.sort();
    assert_eq!(names, ["m", "m", "tenant/b1"], "{names:?}");
}

#[tokio::test]
async fn delete_is_a_409_while_a_model_is_loaded() {
    let store = store_with_models();
    let state = AppState::new(writes_cfg(store.path(), "http://127.0.0.1:1/never-asked"));
    crate::test_support::install(&state, "alone", crate::engine_port::scripted::Scripted::default());
    let app = router(state.clone());
    let (status, v) = delete(app.clone(), "alone").await;
    assert_eq!(status, StatusCode::CONFLICT, "{v}");
    assert!(v["error"].as_str().unwrap().contains("loaded"), "{v}");
    assert!(store.path().join("solo--s/alone.gguf").exists(), "nothing was deleted");

    let mut slot = state.inner.engine.lock();
    state.inner.evict(&mut slot, None);
    drop(slot);
    let (status, v) = delete(app, "alone").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(!store.path().join("solo--s/alone.gguf").exists());
}

#[tokio::test]
async fn regression_the_management_lifecycle_pull_list_load_chat_unload_delete_absent() {
    // regression: `/api/pull` and `/api/delete` were a scripted 501. Here the whole
    // lifecycle runs against a tiny HF fixture and the toy model, with the configured
    // store and endpoint, never the process-global env.
    let bytes = toy_gguf();
    let fixture = hf_fixture(vec![Served::honest("toy.gguf", bytes.clone())], None);
    let store = tempfile::tempdir().unwrap();
    let cfg = || writes_cfg(store.path(), &fixture.url);

    // Pull, and the store lists it.
    let state = AppState::new(cfg());
    let app = router(state.clone());
    let res = send(app, "POST", "/api/pull", r#"{"model":"org/toy","stream":false}"#, Some("k")).await;
    let (status, v) = body_json(res).await;
    assert_eq!((status, &v), (StatusCode::OK, &json!({ "status": "success", "verified": true })), "{v}");

    // A new server of the same store lists it from disk.
    let state = AppState::new(cfg());
    let app = router(state.clone());
    let (status, v) = body_json(send(app.clone(), "GET", "/api/tags", "", Some("k")).await).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["models"].as_array().unwrap().len(), 1, "{v}");
    assert_eq!(v["models"][0]["name"], "toy", "{v}");

    // It loads and chats, by its store name.
    let chat = r#"{"model":"toy","messages":[{"role":"user","content":"a"}],"max_tokens":4}"#;
    let res = send(app.clone(), "POST", "/v1/chat/completions", chat, Some("k")).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["model"], "toy", "{v}");
    assert!(v["choices"][0]["message"]["content"].is_string(), "{v}");

    // While it is loaded, its delete is refused.
    let (status, v) = delete(app.clone(), "toy").await;
    assert_eq!(status, StatusCode::CONFLICT, "{v}");
    assert!(store.path().join("org--toy/resolve/main/toy.gguf").exists());

    // Unloaded, it deletes.
    let mut slot = state.inner.engine.lock();
    state.inner.evict(&mut slot, None);
    drop(slot);
    let (status, v) = delete(app, "toy").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(!store.path().join("org--toy/resolve/main/toy.gguf").exists());

    // A new server of the same store has nothing, and chat finds no model.
    let state = AppState::new(cfg());
    let app = router(state);
    let (status, v) = body_json(send(app.clone(), "GET", "/api/tags", "", Some("k")).await).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["models"].as_array().unwrap().len(), 0, "{v}");
    let res = send(app, "POST", "/v1/chat/completions", chat, Some("k")).await;
    assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
}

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

/// The partial files directly in `dir`.
fn partials_in(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "partial"))
        .collect();
    found.sort();
    found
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

#[tokio::test]
async fn pull_rejects_a_repo_that_is_a_path_in_disguise() {
    // regression: `org\..\evil` passed the path check (a backslash is no separator on
    // Linux) and would have been a store folder joined onto the models root on Windows.
    let store = tempfile::tempdir().unwrap();
    let app = router(AppState::new(writes_cfg(store.path(), "http://127.0.0.1:1/never-asked")));
    for body in [r#"{"model":"org\\..\\evil"}"#, r#"{"model":"org/../evil"}"#, r#"{"model":"org/.."}"#] {
        let (status, v) = body_json(send(app.clone(), "POST", "/api/pull", body, Some("k")).await).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {v}");
    }
    assert!(std::fs::read_dir(store.path()).unwrap().next().is_none(), "nothing was resolved or stored");
}

#[tokio::test]
async fn delete_is_a_409_while_a_model_load_is_in_flight_and_goes_once_it_clears() {
    let store = store_with_models();
    let state = AppState::new(writes_cfg(store.path(), "http://127.0.0.1:1/never-asked"));
    let app = router(state.clone());

    // The guard `with_loaded` holds around a load: the delete waits out the load, and the
    // load's end frees it — never a delete racing the publish.
    let loading = crate::handlers::LoadGuard::begin(&state.inner);
    let (status, v) = delete(app.clone(), "alone").await;
    assert_eq!(status, StatusCode::CONFLICT, "{v}");
    assert!(v["error"].as_str().unwrap().contains("loading"), "{v}");
    assert!(store.path().join("solo--s/alone.gguf").exists(), "nothing was deleted");

    drop(loading);
    let (status, v) = delete(app, "alone").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(!store.path().join("solo--s/alone.gguf").exists());
}
