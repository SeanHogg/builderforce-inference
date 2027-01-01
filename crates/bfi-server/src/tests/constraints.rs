//! The `response_format` / `format` / `grammar` validation of `/v1/completions`, the Ollama
//! routes and `/v1/messages`: as strict as `/v1/chat/completions`, before any model work.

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

#[tokio::test]
async fn regression_an_empty_ollama_format_is_no_format() {
    // regression: clients that always send the field got a 400 for the `""` Ollama takes as none.
    let app = router(AppState::new(ServerConfig::default()));
    for (uri, base) in [("/api/chat", r#""messages":[{"role":"user","content":"hi"}]"#), ("/api/generate", r#""prompt":"hi""#)] {
        for format in [r#""""#, r#"" ""#, "null"] {
            let res = send(app.clone(), "POST", uri, &format!(r#"{{{base},"format":{format},"stream":false}}"#), None).await;
            assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri} {format}: on to the missing model");
        }
        let (status, v) = json_error_of(&app, uri, &format!(r#"{{{base},"format":"xml"}}"#)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {v}");
    }
}

#[tokio::test]
async fn regression_messages_refuses_structured_output_it_does_not_enforce() {
    // regression: both fields were ignored, and a schema request got free text.
    let app = router(AppState::new(ServerConfig::default()));
    let base = r#""max_tokens":8,"messages":[{"role":"user","content":"hi"}]"#;
    let format = r#"{"type":"json_schema","schema":{"type":"object"}}"#;
    for stream in ["false", "true"] {
        for (asked, field) in [
            (format!(r#""output_config":{{"format":{format}}}"#), "output_config.format"),
            (format!(r#""output_format":{format}"#), "output_format"),
        ] {
            let (status, v) = json_error_of(&app, "/v1/messages", &format!(r#"{{{base},{asked},"stream":{stream}}}"#)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{asked}: {v}");
            let error = v["error"].as_str().unwrap();
            assert!(error.contains(field) && error.contains("not enforced"), "{error}");
        }
    }
    for asked in [r#""output_config":{"effort":"low"}"#, r#""output_config":{"format":null}"#, r#""output_format":null"#] {
        let res = send(app.clone(), "POST", "/v1/messages", &format!("{{{base},{asked}}}"), None).await;
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE, "{asked}: nothing to enforce");
    }
}
