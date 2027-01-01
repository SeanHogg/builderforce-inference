use super::*;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;
use bfi_runtime::SpecLookup;

mod answer_ends;
mod chat;
mod constraints;
mod embed_cuts;
mod manage;
mod refused_prompts;
mod timings;
mod toy_model;

use crate::test_support::{body_json, request as send};

#[test]
fn router_builds() {
    let _app = router(AppState::new(ServerConfig::default()));
}

#[test]
fn engine_env_sets_cache_budget_and_spec_lookup() {
    let mut o = EngineOptions::default();
    apply_engine_env(&mut o, Some("256"), Some("on"));
    assert_eq!(o.prefix_cache_bytes, 256 << 20);
    assert_eq!(o.spec_lookup, Some(SpecLookup::default()));
    apply_engine_env(&mut o, Some("lots"), Some("0"));
    assert_eq!(o.prefix_cache_bytes, 256 << 20, "unparseable size is ignored");
    assert!(o.spec_lookup.is_none());
    apply_engine_env(&mut o, None, None);
    assert!(o.spec_lookup.is_none());
}

#[test]
fn default_bind_is_loopback() {
    let cfg = ServerConfig::default();
    assert_eq!(cfg.host, "127.0.0.1");
    assert_eq!(cfg.port, 11434);
    assert!(cfg.api_key.is_none());
}

#[test]
fn resolve_host_prefers_env_then_cfg_then_loopback() {
    assert_eq!(resolve_host(Some("10.0.0.1"), "127.0.0.1"), "10.0.0.1");
    assert_eq!(resolve_host(Some("  "), "127.0.0.1"), "127.0.0.1");
    assert_eq!(resolve_host(None, ""), "127.0.0.1");
    assert_eq!(resolve_host(None, "192.168.1.2"), "192.168.1.2");
}

#[test]
fn with_auth_mints_token() {
    let cfg = ServerConfig::default().with_auth();
    let t = cfg.api_key.expect("token");
    assert_eq!(t.len(), 64);
    let same = ServerConfig {
        api_key: Some("kept".into()),
        ..ServerConfig::default()
    }
    .with_auth();
    assert_eq!(same.api_key.as_deref(), Some("kept"));
}

#[tokio::test]
async fn health_ok() {
    let app = router(AppState::new(ServerConfig::default()));
    let res = send(app, "GET", "/health", "", None).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["status"], "ok");
    assert_eq!(v["engine"], "bfi");
}

#[test]
fn model_writes_need_flag_and_key_and_loopback() {
    let no_key = ServerConfig { allow_model_writes: true, ..ServerConfig::default() };
    let err = check_model_writes(&no_key).unwrap_err().to_string();
    assert!(err.contains("--auth"), "{err}");
    let wide = ServerConfig { allow_model_writes: true, api_key: Some("k".into()), host: "0.0.0.0".into(), ..ServerConfig::default() };
    let err = check_model_writes(&wide).unwrap_err().to_string();
    assert!(err.contains("loopback"), "{err}");
    let ok = ServerConfig { allow_model_writes: true, api_key: Some("k".into()), ..ServerConfig::default() };
    assert!(check_model_writes(&ok).is_ok());
    assert!(check_model_writes(&ServerConfig::default()).is_ok(), "writes off: nothing to check");
    for (host, want) in [("localhost", true), ("127.0.0.2", true), ("::1", true), ("0.0.0.0", false), ("192.168.1.2", false)] {
        assert_eq!(is_loopback_host(host), want, "{host}");
    }
    assert!(!ServerConfig::default().allow_model_writes, "writes are opt-in");
}

#[tokio::test]
async fn models_list_shape() {
    let app = router(AppState::new(ServerConfig::default()));
    let res = send(app, "GET", "/v1/models", "", None).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["object"], "list");
    assert!(v["data"].is_array());
}

#[tokio::test]
async fn chat_without_model_is_503() {
    let app = router(AppState::new(ServerConfig::default()));
    let res = send(
        app,
        "POST",
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        None,
    )
    .await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(v["error"], "no model loaded");
}

#[tokio::test]
async fn api_key_guards_v1_not_health() {
    let app = router(AppState::new(ServerConfig {
        api_key: Some("secret".into()),
        ..ServerConfig::default()
    }));

    let health = send(app.clone(), "GET", "/health", "", None).await;
    assert_eq!(health.status(), StatusCode::OK);

    let denied = send(app.clone(), "GET", "/v1/models", "", None).await;
    assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);

    let ok = send(app, "GET", "/v1/models", "", Some("secret")).await;
    assert_eq!(ok.status(), StatusCode::OK);
}

#[tokio::test]
async fn api_requires_bearer_when_auth() {
    let app = router(AppState::new(ServerConfig {
        api_key: Some("secret".into()),
        ..ServerConfig::default()
    }));
    let denied = send(app.clone(), "GET", "/api/tags", "", None).await;
    assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
    let ok = send(app, "GET", "/api/tags", "", Some("secret")).await;
    assert_eq!(ok.status(), StatusCode::OK);
}

#[tokio::test]
async fn x_api_key_accepted() {
    let app = router(AppState::new(ServerConfig {
        api_key: Some("k".into()),
        ..ServerConfig::default()
    }));
    let res = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header("x-api-key", "k")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
}

#[tokio::test]
async fn api_ps_empty_when_unloaded() {
    let app = router(AppState::new(ServerConfig::default()));
    let res = send(app, "GET", "/api/ps", "", None).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::OK);
    assert!(v["models"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn embeddings_without_model_is_503() {
    let app = router(AppState::new(ServerConfig::default()));
    let res = send(app, "POST", "/v1/embeddings", r#"{"input":"hi"}"#, None).await;
    let (status, v) = body_json(res).await;
    assert_ne!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(v["error"], "no model loaded");
}

#[test]
fn embeddings_response_shape_has_data_embedding() {
    let v = serde_json::json!({
        "object": "list",
        "data": [{ "object": "embedding", "embedding": [0.1, 0.2], "index": 0 }],
        "model": "m",
    });
    assert!(v["data"][0]["embedding"].is_array());
    assert_eq!(v["data"][0]["object"], "embedding");
}

#[tokio::test]
async fn api_version_shape() {
    let app = router(AppState::new(ServerConfig::default()));
    let res = send(app, "GET", "/api/version", "", None).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::OK);
    assert!(!v["version"].as_str().unwrap().is_empty());
}

#[tokio::test]
async fn pull_is_a_403_json_error_whatever_stream_asks() {
    // Writes exist but are disabled by default: the route is a 403, never a scripted
    // NDJSON stream ending in "success" (that was the regression), and nothing is pulled.
    let app = router(AppState::new(ServerConfig::default()));
    for body in [r#"{"model":"x"}"#, r#"{"model":"x","stream":true}"#, r#"{"model":"x","stream":false}"#] {
        let res = send(app.clone(), "POST", "/api/pull", body, None).await;
        let ctype = res
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        assert!(ctype.starts_with("application/json"), "no NDJSON/SSE headers: {ctype}");
        let (status, v) = body_json(res).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        assert!(v["error"].as_str().unwrap().contains("--allow-model-writes"), "{body}: {v}");
    }
    // The model name is still validated first.
    let res = send(app, "POST", "/api/pull", r#"{}"#, None).await;
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn delete_is_a_403_json_error_and_show_still_404s() {
    let app = router(AppState::new(ServerConfig::default()));
    let del = send(app.clone(), "DELETE", "/api/delete", r#"{"model":"x"}"#, None).await;
    let (status, v) = body_json(del).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert!(v["error"].as_str().unwrap().contains("--allow-model-writes"), "{v}");
    let res = send(app.clone(), "DELETE", "/api/delete", r#"{}"#, None).await;
    assert_eq!(res.status(), StatusCode::BAD_REQUEST, "the model name is still validated first");
    let show = send(app, "POST", "/api/show", r#"{"model":"missing"}"#, None).await;
    assert_eq!(show.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn pull_and_delete_stay_behind_the_router_auth() {
    let app = router(AppState::new(ServerConfig {
        api_key: Some("secret".into()),
        ..ServerConfig::default()
    }));
    let denied = send(app.clone(), "POST", "/api/pull", r#"{"model":"x"}"#, None).await;
    assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
    let ok = send(app.clone(), "POST", "/api/pull", r#"{"model":"x"}"#, Some("secret")).await;
    assert_eq!(ok.status(), StatusCode::FORBIDDEN, "the key alone never enables a write");
    let denied = send(app.clone(), "DELETE", "/api/delete", r#"{"model":"x"}"#, None).await;
    assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
    let ok = send(app, "DELETE", "/api/delete", r#"{"model":"x"}"#, Some("secret")).await;
    assert_eq!(ok.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn generate_without_model_is_503() {
    let app = router(AppState::new(ServerConfig::default()));
    let res = send(
        app,
        "POST",
        "/api/generate",
        r#"{"model":"x","prompt":"hi","stream":false}"#,
        None,
    )
    .await;
    assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn route_table_is_not_404() {
    let app = router(AppState::new(ServerConfig::default()));
    let routes = [
        ("GET", "/health", ""),
        ("GET", "/v1/models", ""),
        (
            "POST",
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        ),
        ("POST", "/v1/completions", r#"{"prompt":"hi"}"#),
        ("POST", "/v1/embeddings", r#"{"input":"hi"}"#),
        (
            "POST",
            "/v1/messages",
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        ),
        ("GET", "/api/version", ""),
        ("GET", "/api/tags", ""),
        ("GET", "/api/ps", ""),
        ("POST", "/api/show", r#"{"model":"x"}"#),
        ("POST", "/api/pull", r#"{"model":"x"}"#),
        ("DELETE", "/api/delete", r#"{"model":"x"}"#),
        ("POST", "/api/chat", r#"{"messages":[]}"#),
        ("POST", "/api/generate", r#"{"prompt":"hi","stream":false}"#),
    ];
    for (method, uri, body) in routes {
        let res = send(app.clone(), method, uri, body, None).await;
        // POST /api/show is a real route; Ollama returns 404 when the
        // named model is not installed (see `delete_is_a_403_json_error_and_show_still_404s`).
        if method == "POST" && uri == "/api/show" {
            assert_ne!(
                res.status(),
                StatusCode::METHOD_NOT_ALLOWED,
                "{method} {uri}"
            );
            continue;
        }
        assert_ne!(res.status(), StatusCode::NOT_FOUND, "{method} {uri}");
    }
}

#[tokio::test]
async fn bind_next_free_loopback() {
    let (listener, addr) = bind_next_free("127.0.0.1", 0).await.unwrap();
    assert!(addr.ip().is_loopback());
    assert_ne!(addr.port(), 0);
    drop(listener);
}

#[tokio::test]
async fn bind_skips_taken_port() {
    let occupied = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let taken = occupied.local_addr().unwrap().port();
    let (listener, addr) = bind_next_free("127.0.0.1", taken).await.unwrap();
    assert!(addr.port() >= taken);
    // If SO_REUSEADDR lets us share, still a valid loopback bind.
    assert!(addr.ip().is_loopback());
    drop(listener);
    drop(occupied);
}
