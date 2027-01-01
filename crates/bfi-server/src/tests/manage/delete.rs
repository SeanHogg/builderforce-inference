//! Deletes: what each name answers, and what becomes of the loaded model.

use axum::http::StatusCode;
use serde_json::json;

use super::delete;
use super::fixture::{toy_gguf, writes_cfg};
use crate::engine_port::scripted::{Pause, Scripted};
use crate::test_support::{add_tenant_models, body_json, install_from, request as send};
use crate::{router, AppState};

/// The file of the one model named `alone`.
const ALONE: &str = "solo--s/alone.gguf";

/// A temp store with two plain models of one name, a tenant base and its adapter.
fn store_with_models() -> tempfile::TempDir {
    let store = tempfile::tempdir().unwrap();
    for file in ["a--x/m.gguf", "b--y/m.gguf", ALONE] {
        let path = store.path().join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"GGUF").unwrap();
    }
    add_tenant_models(store.path());
    store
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
    assert!(!store.path().join(ALONE).exists());
    let mut names: Vec<String> = crate::handlers::installed_in(store.path()).iter().map(|m| m.name.clone()).collect();
    names.sort();
    assert_eq!(names, ["m", "m", "tenant/b1"], "{names:?}");
}

/// A server over [`store_with_models`] whose loaded model `name` is `engine`, from `file` there.
fn serving(name: &str, file: &str, engine: Scripted) -> (AppState, tempfile::TempDir) {
    let store = store_with_models();
    let state = AppState::new(writes_cfg(store.path(), "http://127.0.0.1:1/never-asked"));
    install_from(&state, name, &store.path().join(file), engine);
    (state, store)
}

fn loaded_name(state: &AppState) -> Option<String> {
    state.inner.published.read().as_ref().map(|m| m.name.clone())
}

#[tokio::test]
async fn regression_a_delete_of_the_idle_loaded_model_unloads_it() {
    // regression: once a model was loaded, nothing could be deleted until a restart.
    let (state, store) = serving("alone", ALONE, Scripted::default());
    let (status, v) = delete(router(state.clone()), "alone").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(!store.path().join(ALONE).exists());
    assert_eq!(loaded_name(&state), None);
    assert!(state.inner.engine.lock().is_none(), "its memory is given back");
}

#[tokio::test]
async fn regression_another_loaded_model_outlives_a_delete() {
    // The loaded one is the toy model, loaded from its file by a chat.
    let store = store_with_models();
    std::fs::write(store.path().join("toy.gguf"), toy_gguf()).unwrap();
    let app = router(AppState::new(writes_cfg(store.path(), "http://127.0.0.1:1/never-asked")));
    let chat = json!({ "model": "toy", "messages": [{ "role": "user", "content": "a" }], "max_tokens": 1 }).to_string();
    let (status, v) = body_json(send(app.clone(), "POST", "/v1/chat/completions", &chat, Some("k")).await).await;
    assert_eq!(status, StatusCode::OK, "{v}");

    let (status, v) = delete(app.clone(), "alone").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(!store.path().join(ALONE).exists());
    let (_, v) = body_json(send(app, "GET", "/api/ps", "", Some("k")).await).await;
    assert_eq!(v["models"].as_array().unwrap().len(), 1, "{v}");
    assert_eq!(v["models"][0]["name"], "toy", "{v}");
}

#[tokio::test]
async fn a_refused_delete_never_unloads_the_model() {
    for (name, file, status) in [
        ("tenant/b1", "tenant/b1/model.gguf", StatusCode::CONFLICT),
        ("m", "a--x/m.gguf", StatusCode::CONFLICT),
        ("ghost", ALONE, StatusCode::NOT_FOUND),
    ] {
        let (state, _store) = serving(name, file, Scripted::default());
        let (got, v) = delete(router(state.clone()), name).await;
        assert_eq!(got, status, "{name}: {v}");
        assert_eq!(loaded_name(&state).as_deref(), Some(name));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn delete_is_a_409_while_the_engine_is_busy_and_goes_once_it_is_done() {
    let (pause, paused, resume) = Pause::after(1);
    let (state, store) = serving("alone", ALONE, Scripted { pause: Some(pause), ..Scripted::saying(&["a", "b"], 3) });
    let generating = tokio::spawn({
        let state = state.clone();
        async move { send(router(state), "POST", "/api/generate", r#"{"model":"alone","prompt":"hi","stream":false}"#, Some("k")).await.status() }
    });
    paused.recv().expect("the generation is under way");
    let (status, v) = delete(router(state.clone()), "alone").await;
    assert_eq!(status, StatusCode::CONFLICT, "{v}");
    assert!(store.path().join(ALONE).exists(), "nothing was deleted");
    assert_eq!(loaded_name(&state).as_deref(), Some("alone"), "nor unloaded");

    resume.send(()).unwrap();
    assert_eq!(generating.await.unwrap(), StatusCode::OK, "undisturbed");
    let (status, v) = delete(router(state), "alone").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(!store.path().join(ALONE).exists());
}
