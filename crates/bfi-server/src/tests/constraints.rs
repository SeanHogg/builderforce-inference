//! The `response_format` / `format` / `grammar` validation of `/v1/completions` and the
//! Ollama routes: the same parser as `/v1/chat/completions`, before any model work.

use super::*;

/// The status and body of a POST, asserting the answer is a JSON error, never a stream.
async fn json_error_of(app: &axum::Router, uri: &str, body: &str) -> (StatusCode, serde_json::Value) {
    let res = send(app.clone(), "POST", uri, body, None).await;
    let ctype = res
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    assert!(ctype.starts_with("application/json"), "no stream begins: {ctype}");
    body_json(res).await
}

#[tokio::test]
async fn completions_json_object_and_supported_grammar_reach_the_no_model_503() {
    let app = router(AppState::new(ServerConfig::default()));
    for body in [
        r#"{"prompt":"hi","response_format":{"type":"json_object"}}"#,
        r#"{"prompt":"hi","response_format":"json"}"#,
        r#"{"prompt":"hi","grammar":"root ::= id(1) | id(2)"}"#,
        r#"{"prompt":"hi","grammar":"root ::= \"yes\""}"#,
    ] {
        let res = send(app.clone(), "POST", "/v1/completions", body, None).await;
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE, "{body}");
    }
}

#[tokio::test]
async fn completions_schema_and_unknown_grammar_are_400_before_a_stream_begins() {
    let app = router(AppState::new(ServerConfig::default()));
    for (body, says) in [
        (
            r#"{"prompt":"hi","stream":true,"response_format":{"type":"json_schema","json_schema":{"name":"out","schema":{"type":"object"}}}}"#,
            "json_schema",
        ),
        (r#"{"prompt":"hi","stream":true,"grammar":"root ::= object"}"#, "unsupported grammar"),
        (r#"{"prompt":"hi","grammar":"root ::= [a-z]+"}"#, "unsupported grammar"),
    ] {
        let (status, v) = json_error_of(&app, "/v1/completions", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(v["error"].as_str().unwrap().contains(says), "{body}: {v}");
    }
}

#[tokio::test]
async fn ollama_format_json_is_accepted_and_schemas_are_400() {
    let app = router(AppState::new(ServerConfig::default()));
    for (uri, base) in [
        ("/api/chat", r#""messages":[{"role":"user","content":"hi"}]"#),
        ("/api/generate", r#""prompt":"hi""#),
    ] {
        for stream in [r#""stream":false"#, r#""stream":true"#] {
            // `format: "json"` reaches the normal no-model 503.
            let body = format!(r#"{{{base},"format":"json",{stream}}}"#);
            let res = send(app.clone(), "POST", uri, &body, None).await;
            assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri} {body}");

            // A raw schema object is refused, never decoded unconstrained.
            let body = format!(r#"{{{base},"format":{{"type":"object","properties":{{"x":{{"type":"string"}}}}}},{stream}}}"#);
            let (status, v) = json_error_of(&app, uri, &body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {body}");
            assert!(v["error"].as_str().unwrap().contains("unsupported"), "{uri} {body}: {v}");

            // `json_schema` too.
            let body = format!(r#"{{{base},"format":{{"type":"json_schema","json_schema":{{"name":"out","schema":{{"type":"object"}}}}}},{stream}}}"#);
            let (status, v) = json_error_of(&app, uri, &body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {body}");
            assert!(v["error"].as_str().unwrap().contains("json_schema"), "{uri} {body}: {v}");
        }
    }
}
