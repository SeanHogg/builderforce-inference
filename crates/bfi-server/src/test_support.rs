//! Test-only helpers: requests through the real router, reading their bodies, and a
//! server whose loaded model is the scripted engine.

use std::path::Path;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, Response, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

use crate::engine_port::scripted::Scripted;
use crate::handlers::Source;
use crate::{router, AppState, Loaded, ServerConfig};

/// Long enough for a loaded test machine, short enough that a hang fails the test.
pub(crate) const PATIENCE: Duration = Duration::from_secs(10);

/// Load `engine` into `state` as the model `name`, from no file.
pub(crate) fn install(state: &AppState, name: &str, engine: Scripted) {
    install_with(state, name, engine, None);
}

/// [`install`], as if it had been loaded from the GGUF at `path`, which must be there.
pub(crate) fn install_from(state: &AppState, name: &str, path: &Path, engine: Scripted) {
    let source = Source::of(name, path, None).expect("the model's file is there");
    install_with(state, name, engine, Some(source));
}

fn install_with(state: &AppState, name: &str, engine: Scripted, source: Option<Source>) {
    let mut slot = state.inner.engine.lock();
    state.inner.install(&mut slot, Loaded { trace_id: None, name: name.into(), engine: Box::new(engine), unreported_load_ms: 0.0, source, template_warning: Default::default() });
}

/// Put a tenant's base `tenant/b1` and the adapter `tenant/l1` over it in `store`, each a
/// manifest and its files.
pub(crate) fn add_tenant_models(store: &Path) {
    let manifest = |id: &str, format: &str, extra: &str| {
        format!(r#"{{"id":"{id}","tenantId":1,"format":"{format}","architecture":"qwen3","license":"mit"{extra}}}"#)
    };
    let gguf_files = r#","files":[{"path":"model.gguf","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":4}]"#;
    let adapter_files = r#","adapterOf":"b1","files":[{"path":"adapter_config.json","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":7},{"path":"adapter_model.safetensors","sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","bytes":1}]"#;
    for (id, format, extra, files) in [
        ("b1", "gguf", gguf_files, vec![("model.gguf", &b"GGUF"[..])]),
        ("l1", "lora-adapter", adapter_files, vec![("adapter_config.json", br#"{"r":8}"#), ("adapter_model.safetensors", b"x")]),
    ] {
        let art = store.join("tenant").join(id);
        std::fs::create_dir_all(&art).unwrap();
        std::fs::write(art.join("manifest.json"), manifest(id, format, extra)).unwrap();
        for (file, bytes) in files {
            std::fs::write(art.join(file), bytes).unwrap();
        }
    }
}

/// A server whose loaded model "m" is `engine`.
pub(crate) fn serving_engine(engine: Scripted) -> AppState {
    let state = AppState::new(ServerConfig::default());
    install(&state, "m", engine);
    state
}

/// A server whose loaded model "m" answers `pieces` to a 7-token prompt.
pub(crate) fn serving(pieces: &[&str]) -> AppState {
    serving_engine(Scripted::saying(pieces, 7))
}

/// One request to `app`: a JSON body when `body` is not empty, a bearer token when
/// `auth` is given.
pub(crate) async fn request(app: axum::Router, method: &str, uri: &str, body: &str, auth: Option<&str>) -> Response<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    if !body.is_empty() {
        b = b.header("content-type", "application/json");
    }
    if let Some(t) = auth {
        b = b.header("authorization", format!("Bearer {t}"));
    }
    app.oneshot(b.body(Body::from(body.to_string())).unwrap()).await.unwrap()
}

/// The whole body as text.
pub(crate) async fn body_text(res: Response<Body>) -> String {
    String::from_utf8(res.into_body().collect().await.expect("body").to_bytes().to_vec()).unwrap()
}

/// The status and the body as text.
pub(crate) async fn read(res: Response<Body>) -> (StatusCode, String) {
    let status = res.status();
    (status, body_text(res).await)
}

/// The status and the body as JSON (`Null` when it is not JSON).
pub(crate) async fn body_json(res: Response<Body>) -> (StatusCode, Value) {
    let (status, text) = read(res).await;
    (status, serde_json::from_str(&text).unwrap_or(Value::Null))
}

/// POST `body` to `uri` on a router over `state`: the status and the body text.
pub(crate) async fn post(state: &AppState, uri: &str, body: &str) -> (StatusCode, String) {
    read(request(router(state.clone()), "POST", uri, body, None).await).await
}

/// GET `uri` on a router over `state`: the status and the body text.
pub(crate) async fn get(state: &AppState, uri: &str) -> (StatusCode, String) {
    read(request(router(state.clone()), "GET", uri, "", None).await).await
}

/// POST `body` to `route`, assert a 200 whose JSON has `expected` (JSON pointer, count)
/// as its token counts, and return the JSON.
pub(crate) async fn assert_usage(state: &AppState, route: &str, body: &str, expected: &[(&str, u64)]) -> Value {
    let (status, text) = post(state, route, body).await;
    assert_eq!(status, StatusCode::OK, "{route}: {text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    for (at, n) in expected {
        assert_eq!(v.pointer(at).and_then(Value::as_u64), Some(*n), "{route} {at}: {text}");
    }
    v
}

/// Wait, at most [`PATIENCE`], until nothing holds the engine.
pub(crate) async fn engine_freed(state: &AppState) {
    let s = state.clone();
    tokio::time::timeout(PATIENCE, tokio::task::spawn_blocking(move || drop(s.inner.engine.lock())))
        .await
        .expect("the engine is freed")
        .unwrap();
}
