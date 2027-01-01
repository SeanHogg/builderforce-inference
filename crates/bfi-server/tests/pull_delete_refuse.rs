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
async fn pull_and_delete_are_403_by_default_and_leave_the_store_untouched() {
    // regression: the routes answered a scripted success and nothing proved the store
    // was untouched. The operations exist now, but writes are disabled by default (403);
    // the enabled path is proven in `src/tests/manage.rs`. Here the server scans the
    // store this env points at, with one installed model in it.
    let store = tempfile::tempdir().unwrap();
    let file = store.path().join("org--m").join("Q4_pull_delete_test.gguf");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let bytes = b"GGUF pull/delete must never touch these bytes".to_vec();
    std::fs::write(&file, &bytes).unwrap();
    std::env::set_var("BFI_MODELS_DIR", store.path());
    let app = bfi_server::router(bfi_server::AppState::new(bfi_server::ServerConfig::default()));

    let (status, v) = request(app.clone(), "GET", "/api/tags", "").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let models = v["models"].as_array().expect("models");
    assert_eq!(models.len(), 1, "the server scans the temp store: {v}");
    let name = models[0]["name"].as_str().expect("a model name").to_string();

    let mut bodies = vec![
        ("POST", "/api/pull", r#"{"model":"x"}"#.to_string()),
        ("POST", "/api/pull", r#"{"model":"x","stream":true}"#.to_string()),
        ("POST", "/api/pull", r#"{"model":"x","stream":false}"#.to_string()),
    ];
    // The delete names the model the store actually has.
    bodies.push(("DELETE", "/api/delete", json!({ "model": name }).to_string()));
    for (method, uri, body) in bodies {
        let (status, v) = request(app.clone(), method, uri, &body).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} {uri} {body}: {v}");
        assert!(v["error"].as_str().unwrap().contains("--allow-model-writes"), "{method} {uri} {body}: {v}");
    }
    std::env::remove_var("BFI_MODELS_DIR");

    assert_eq!(std::fs::read(&file).unwrap(), bytes, "the refused delete left the model file untouched");
    let mut entries = store.path().read_dir().unwrap();
    assert_eq!(entries.next().unwrap().unwrap().file_name(), "org--m");
    assert!(entries.next().is_none(), "the refusals created nothing else in the store");
}
