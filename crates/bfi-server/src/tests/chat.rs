//! The request-validation cases of `/v1/chat/completions`: tools, tool_choice,
//! response_format and grammar, without a model.

use super::*;

#[tokio::test]
async fn chat_tools_accepted_without_model() {
    let app = router(AppState::new(ServerConfig::default()));
    let body = r#"{
        "model":"x",
        "messages":[{"role":"user","content":"hi"}],
        "tools":[{"type":"function","function":{"name":"f","parameters":{}}}],
        "tool_choice":"auto",
        "response_format":{"type":"json_object"}
    }"#;
    let res = send(app, "POST", "/v1/chat/completions", body, None).await;
    assert_ne!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_ne!(res.status(), StatusCode::BAD_REQUEST);
    assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn chat_required_tool_choice_without_tools_is_400() {
    let app = router(AppState::new(ServerConfig::default()));
    let body = r#"{
        "model":"x",
        "messages":[{"role":"user","content":"hi"}],
        "tool_choice":"required"
    }"#;
    let res = send(app, "POST", "/v1/chat/completions", body, None).await;
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn chat_unknown_tool_choice_is_400() {
    let app = router(AppState::new(ServerConfig::default()));
    let body = r#"{
        "model":"x",
        "messages":[{"role":"user","content":"hi"}],
        "tools":[{"type":"function","function":{"name":"f","parameters":{}}}],
        "tool_choice":"banana"
    }"#;
    let res = send(app, "POST", "/v1/chat/completions", body, None).await;
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn chat_tool_choice_object_accepted_without_model() {
    let app = router(AppState::new(ServerConfig::default()));
    let body = r#"{
        "model":"x",
        "messages":[{"role":"user","content":"hi"}],
        "tools":[{"type":"function","function":{"name":"f","parameters":{}}}],
        "tool_choice":{"type":"function","function":{"name":"f"}}
    }"#;
    let res = send(app, "POST", "/v1/chat/completions", body, None).await;
    assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn chat_json_schema_is_400_before_a_model_loads() {
    // regression: a valid schema was "honored" as a plain JSON object. Refused up front
    // now — streamed or not, so no SSE stream ever begins for it.
    let app = router(AppState::new(ServerConfig::default()));
    for stream in ["", r#","stream":false"#, r#","stream":true"#] {
        let body = format!(
            r#"{{
                "model":"x",
                "messages":[{{"role":"user","content":"hi"}}],
                "response_format":{{"type":"json_schema","json_schema":{{"name":"out","schema":{{"type":"object"}}}}}}{stream}
            }}"#
        );
        let res = send(app.clone(), "POST", "/v1/chat/completions", &body, None).await;
        let ctype = res
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        assert!(ctype.starts_with("application/json"), "no stream begins: {ctype}");
        let (status, v) = body_json(res).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(v["error"].as_str().unwrap().contains("json_schema"), "{body}: {v}");
    }
}

#[tokio::test]
async fn chat_unknown_grammar_is_400_before_a_model_loads() {
    let app = router(AppState::new(ServerConfig::default()));
    for grammar in ["root ::= object", "root ::= [a-z]+"] {
        let body = format!(
            r#"{{
                "model":"x",
                "messages":[{{"role":"user","content":"hi"}}],
                "stream":true,
                "grammar":"{grammar}"
            }}"#
        );
        let res = send(app.clone(), "POST", "/v1/chat/completions", &body, None).await;
        let (status, v) = body_json(res).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(v["error"].as_str().unwrap().contains("unsupported grammar"), "{body}: {v}");
    }
}

#[tokio::test]
async fn chat_supported_grammar_reaches_the_no_model_503() {
    let app = router(AppState::new(ServerConfig::default()));
    // The literal grammar's quotes are JSON-escaped in the body.
    for grammar in ["root ::= \\\"yes\\\"", "root ::= id(1) | id(2)"] {
        let body = format!(
            r#"{{
                "model":"x",
                "messages":[{{"role":"user","content":"hi"}}],
                "grammar":"{grammar}"
            }}"#
        );
        let res = send(app.clone(), "POST", "/v1/chat/completions", &body, None).await;
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE, "{body}");
    }
}

#[tokio::test]
async fn chat_unknown_response_format_is_400() {
    let app = router(AppState::new(ServerConfig::default()));
    let body = r#"{
        "model":"x",
        "messages":[{"role":"user","content":"hi"}],
        "response_format":{"type":"xml"}
    }"#;
    let res = send(app, "POST", "/v1/chat/completions", body, None).await;
    let (status, v) = body_json(res).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(v["error"].as_str().unwrap().contains("xml"));
}

#[tokio::test]
async fn chat_json_schema_missing_schema_is_400() {
    let app = router(AppState::new(ServerConfig::default()));
    let body = r#"{
        "model":"x",
        "messages":[{"role":"user","content":"hi"}],
        "response_format":{"type":"json_schema"}
    }"#;
    let res = send(app, "POST", "/v1/chat/completions", body, None).await;
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}
