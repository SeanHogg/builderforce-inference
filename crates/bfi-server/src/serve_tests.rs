//! `serve_with_ready` reports the port it actually bound, which is the port in `bfi.json`.

use std::time::Duration;

use super::*;

#[tokio::test]
async fn regression_ready_port_is_the_bound_port_written_to_discovery() {
    // Hold the requested port so the server has to walk past it (Ollama on 11434).
    let occupied = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let taken = occupied.local_addr().unwrap().port();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("bfi.json");
    let cfg = ServerConfig {
        host: "127.0.0.1".into(),
        port: taken,
        ..ServerConfig::default()
    };

    let (tx, rx) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(serve_at(cfg, file.clone(), move |addr, d| {
        let _ = tx.send((addr, d.clone()));
    }));
    let (addr, ready) = tokio::time::timeout(Duration::from_secs(10), rx)
        .await
        .expect("server became ready")
        .expect("ready callback ran");

    assert_ne!(addr.port(), taken, "the taken port is not the one reported");
    assert_eq!(ready.port, addr.port());
    let written = discovery::read_at(&file).expect("bfi.json written before ready");
    assert_eq!(written, ready, "ready reports the record clients read");

    server.abort();
    drop(occupied);
}
