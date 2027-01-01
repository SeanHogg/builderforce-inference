//! The whole life of a model, through the public routes alone.

use axum::http::StatusCode;
use serde_json::json;

use super::delete;
use super::fixture::{hf_fixture, toy_gguf, writes_cfg, Served};
use crate::test_support::{body_json, request as send};
use crate::{router, AppState};

#[tokio::test]
async fn regression_the_management_lifecycle_pull_list_load_chat_delete_absent_by_the_pulled_name() {
    // regression: `/api/pull` and `/api/delete` were a scripted 501; then a model answered to
    // its file's stem but not to the name it was pulled by, and was deleted only after the test
    // reached into the server to unload it.
    const PULLED: &str = "org/toy:Q4";
    const FILE: &str = "org--toy/resolve/main/Toy-Q4_K_M.gguf";
    let fixture = hf_fixture(vec![Served::honest("Toy-Q4_K_M.gguf", toy_gguf())], None);
    let store = tempfile::tempdir().unwrap();
    // Each is a server started over the same store.
    let server = || router(AppState::new(writes_cfg(store.path(), &fixture.url)));

    let pull = json!({ "model": PULLED, "stream": false }).to_string();
    let (status, v) = body_json(send(server(), "POST", "/api/pull", &pull, Some("k")).await).await;
    assert_eq!((status, &v), (StatusCode::OK, &json!({ "status": "success", "verified": true })), "{v}");
    assert!(store.path().join(FILE).exists());

    let app = server();
    let (status, v) = body_json(send(app.clone(), "GET", "/api/tags", "", Some("k")).await).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["models"].as_array().unwrap().len(), 1, "{v}");
    assert_eq!(v["models"][0]["name"], "Toy-Q4_K_M", "{v}");
    let (status, v) = body_json(send(app.clone(), "POST", "/api/show", &json!({ "model": PULLED }).to_string(), Some("k")).await).await;
    assert_eq!((status, &v["name"]), (StatusCode::OK, &json!("Toy-Q4_K_M")), "{v}");

    let chat = json!({ "model": PULLED, "messages": [{ "role": "user", "content": "a" }], "max_tokens": 4 }).to_string();
    let (status, v) = body_json(send(app.clone(), "POST", "/v1/chat/completions", &chat, Some("k")).await).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(v["choices"][0]["message"]["content"].is_string(), "{v}");
    assert_eq!(v["model"], PULLED, "it answers under the name asked for: {v}");
    let (_, v) = body_json(send(app.clone(), "GET", "/api/ps", "", Some("k")).await).await;
    assert_eq!(v["models"].as_array().unwrap().len(), 1, "it is loaded: {v}");

    // Loaded and idle: the delete unloads it.
    let (status, v) = delete(app.clone(), PULLED).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(!store.path().join(FILE).exists());
    let (_, v) = body_json(send(app, "GET", "/api/ps", "", Some("k")).await).await;
    assert_eq!(v["models"], json!([]), "{v}");

    let app = server();
    let (status, v) = body_json(send(app.clone(), "GET", "/api/tags", "", Some("k")).await).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["models"].as_array().unwrap().len(), 0, "{v}");
    let res = send(app, "POST", "/v1/chat/completions", &chat, Some("k")).await;
    assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn regression_f16_never_means_the_bf16_file() {
    // regression: a quant was any part of the file's name, so `:F16` found, and removed, the
    // BF16 file.
    const ASKED: &str = "org/toy:F16";
    let store = tempfile::tempdir().unwrap();
    let file = store.path().join("org--toy/resolve/main/Toy-BF16.gguf");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, toy_gguf()).unwrap();
    let app = router(AppState::new(writes_cfg(store.path(), "http://127.0.0.1:1/never-asked")));

    let chat = json!({ "model": ASKED, "messages": [{ "role": "user", "content": "a" }], "max_tokens": 1 }).to_string();
    let (status, v) = body_json(send(app.clone(), "POST", "/v1/chat/completions", &chat, Some("k")).await).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{v}");
    let show = json!({ "model": ASKED }).to_string();
    let (status, v) = body_json(send(app.clone(), "POST", "/api/show", &show, Some("k")).await).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{v}");
    let (status, v) = delete(app.clone(), ASKED).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{v}");
    assert!(file.exists(), "nothing was removed");

    let (status, v) = delete(app, "org/toy:BF16").await;
    assert_eq!(status, StatusCode::OK, "its own quant finds it: {v}");
    assert!(!file.exists());
}

#[tokio::test]
async fn regression_show_answers_to_an_alias_of_a_pulled_model() {
    let store = tempfile::tempdir().unwrap();
    let file = store.path().join("org--toy/resolve/main/Toy-Q4_K_M.gguf");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, toy_gguf()).unwrap();
    std::fs::write(store.path().join("aliases.toml"), "[aliases]\ntiny = \"org/toy:Q4_K_M\"\n").unwrap();
    let app = router(AppState::new(writes_cfg(store.path(), "http://127.0.0.1:1/never-asked")));
    for (name, want) in [("tiny", StatusCode::OK), ("org/toy", StatusCode::OK), ("org/toy:Q8_0", StatusCode::NOT_FOUND), ("ghost", StatusCode::NOT_FOUND)] {
        let (status, v) = body_json(send(app.clone(), "POST", "/api/show", &json!({ "model": name }).to_string(), Some("k")).await).await;
        assert_eq!(status, want, "{name}: {v}");
    }
}
