//! `BFI_BACKEND` and `BFI_DISCOVERY` are the process's, so this test has a process of its
//! own: keep it alone here.

use std::time::Duration;

use bfi_server::{serve, ServerConfig};

#[tokio::test]
async fn regression_a_backend_that_cannot_be_honoured_stops_the_server_at_startup() {
    // regression: the server started, and every request got 503 "no model loaded".
    let dir = tempfile::tempdir().unwrap();
    let discovery = dir.path().join("bfi.json");
    std::env::set_var("BFI_DISCOVERY", &discovery);
    let start = || tokio::time::timeout(Duration::from_secs(5), serve(ServerConfig { port: 0, ..ServerConfig::default() }));
    for name in ["garbage", "gpu0"] {
        std::env::set_var("BFI_BACKEND", name);
        let refused = start().await.expect("it does not start").unwrap_err().to_string();
        assert!(refused.starts_with(&format!("BFI_BACKEND={name}: ")) && refused.contains("available: "), "{refused}");
        assert!(!discovery.exists(), "nothing is published");
    }
    std::env::set_var("BFI_BACKEND", "cpu");
    assert!(start().await.is_err(), "it serves until it is stopped");
}
