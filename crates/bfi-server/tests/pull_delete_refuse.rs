//! `BFI_MODELS_DIR` is the process's, so this test has a process of its own: keep it
//! alone here.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// One request to `app`: a JSON body when `body` is not empty.
async fn request(app: axum::Router, method: &str, uri: &str, body: &str) -> (StatusCode, Value) {
    let mut b = Request::builder().method(method).uri(uri);
    if !body.is_empty() {
        b = b.header("content-type", "application/json");
    }
    let res = app.oneshot(b.body(Body::from(body.to_string())).unwrap()).await.unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

#[tokio::test]
async fn pull_and_delete_are_501_and_leave_the_store_untouched() {
    // regression: the routes answered a scripted success and nothing proved the store
    // was untouched. Here the server reads the store this env points at.
    let store = tempfile::tempdir().unwrap();
    std::env::set_var("BFI_MODELS_DIR", store.path());
    let app = bfi_server::router(bfi_server::AppState::new(bfi_server::ServerConfig::default()));
    let (status, v) = request(app.clone(), "GET", "/api/tags", "").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["models"], json!([]), "the server scans the temp store: {v}");

    for (method, uri, body) in [
        ("POST", "/api/pull", r#"{"model":"x"}"#),
        ("POST", "/api/pull", r#"{"model":"x","stream":true}"#),
        ("POST", "/api/pull", r#"{"model":"x","stream":false}"#),
        ("DELETE", "/api/delete", r#"{"model":"x"}"#),
    ] {
        let (status, v) = request(app.clone(), method, uri, body).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{method} {uri} {body}: {v}");
        assert!(v["error"].as_str().unwrap().contains("not implemented"), "{method} {uri} {body}: {v}");
    }
    std::env::remove_var("BFI_MODELS_DIR");
    assert!(
        store.path().read_dir().unwrap().next().is_none(),
        "the refusals create nothing in the store"
    );
}
