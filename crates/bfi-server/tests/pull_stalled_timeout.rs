//! `BFI_HF_TIMEOUT_MS` is the process's, so this test has a process of its own: keep it
//! alone here.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

/// One request to `app`, with the API key: a JSON body when `body` is not empty.
async fn request(app: axum::Router, method: &str, uri: &str, body: &str) -> (StatusCode, Value) {
    let mut b = Request::builder().method(method).uri(uri).header("authorization", "Bearer k");
    if !body.is_empty() {
        b = b.header("content-type", "application/json");
    }
    let res = app.oneshot(b.body(Body::from(body.to_string())).unwrap()).await.unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

/// A Hub that lists `toy.gguf` and then never finishes its download: its URL, and how many
/// downloads it was asked for.
fn stalled_hub() -> (String, Arc<AtomicUsize>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let downloads = Arc::new(AtomicUsize::new(0));
    let asked = Arc::clone(&downloads);
    std::thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            serve(conn, &asked);
        }
    });
    (url, downloads)
}

fn serve(mut conn: TcpStream, downloads: &AtomicUsize) {
    let mut head = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match conn.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(n) => {
                head.extend_from_slice(&chunk[..n]);
                if head.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
                if head.len() > 64 * 1024 {
                    return;
                }
            }
        }
    }
    let head = String::from_utf8_lossy(&head).into_owned();
    if head.starts_with("GET /api/models/") {
        let body = br#"[{"type":"file","path":"toy.gguf","size":33}]"#;
        let reply = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
        let _ = conn.write_all(reply.as_bytes());
        let _ = conn.write_all(body);
        return;
    }
    downloads.fetch_add(1, Ordering::Relaxed);
    // The download: its head, then silence — the connection stays open forever.
    let _ = conn.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: 33\r\n\r\n");
    let _ = conn.flush();
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

#[tokio::test]
async fn a_stalled_download_times_out_publishes_nothing_and_frees_the_write() {
    // How long the Hub may send nothing, made short for the test but long
    // enough for the listing on a busy machine; the default is a minute.
    std::env::set_var("BFI_HF_TIMEOUT_MS", "1000");
    let (hub, downloads) = stalled_hub();
    let store = tempfile::tempdir().unwrap();
    let cfg = bfi_server::ServerConfig {
        api_key: Some("k".into()),
        allow_model_writes: true,
        models_dir: Some(store.path().to_path_buf()),
        hf_endpoint: Some(hub),
        ..bfi_server::ServerConfig::default()
    };
    let app = bfi_server::router(bfi_server::AppState::new(cfg));

    let (status, v) = request(app.clone(), "POST", "/api/pull", r#"{"model":"org/toy","stream":false}"#).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "the silence ends the pull, not a hang: {v}");
    assert!(downloads.load(Ordering::Relaxed) > 0, "it was the download that stalled, not the listing");

    let main = store.path().join("org--toy").join("resolve").join("main");
    assert!(!main.join("toy.gguf").exists(), "never published");
    let (status, v) = request(app.clone(), "GET", "/api/tags", "").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["models"].as_array().unwrap().len(), 0, "{v}");

    // The write slot left with the failed pull: a later write is answered on its merits
    // (a 404 here), never a 409 for the dead pull.
    let (status, v) = request(app, "DELETE", "/api/delete", r#"{"model":"toy"}"#).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{v}");
    std::env::remove_var("BFI_HF_TIMEOUT_MS");
}
