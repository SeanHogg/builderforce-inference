use super::*;
use crate::ServerConfig;

/// A state that allows writes, for the gate tests.
fn writes_state(allow: bool, key: Option<&str>) -> AppState {
    AppState::new(ServerConfig { allow_model_writes: allow, api_key: key.map(str::to_string), ..ServerConfig::default() })
}

#[test]
fn writes_need_the_flag_and_a_key_in_the_handler_too() {
    // regression: the routes answered 501 for everyone; the gate is now the flag AND the
    // key, defended in the handler for an AppState built without `serve`'s bind-time check.
    let plain = writes_state(false, None);
    assert!(matches!(writes_enabled(&plain), Err(ApiError::Forbidden(_))));
    let keyed = writes_state(false, Some("k"));
    assert!(matches!(writes_enabled(&keyed), Err(ApiError::Forbidden(_))), "the key alone is not enough");
    let flagged = writes_state(true, None);
    assert!(matches!(writes_enabled(&flagged), Err(ApiError::Forbidden(_))), "the flag alone is not enough");
    assert!(writes_enabled(&writes_state(true, Some("k"))).is_ok());
}

#[test]
fn writes_need_a_loopback_host_in_the_handler_too() {
    // Defense in depth for an AppState built without `serve`'s bind-time check: the flag
    // and the key are not enough on a public host.
    let open = AppState::new(ServerConfig { allow_model_writes: true, api_key: Some("k".into()), host: "0.0.0.0".into(), ..ServerConfig::default() });
    let err = writes_enabled(&open).expect_err("a public bind never writes, whatever the flag and key");
    assert!(matches!(err, ApiError::Forbidden(_)), "{}", err.message());
    assert!(writes_enabled(&writes_state(true, Some("k"))).is_ok(), "loopback, the flag and a key are");
}

#[test]
fn one_write_at_a_time_and_the_next_after_it() {
    let state = writes_state(true, Some("k"));
    let permit = WritePermit::begin(&state.inner).expect("the first begins");
    assert!(WritePermit::begin(&state.inner).is_none(), "a second is refused while one runs");
    drop(permit);
    assert!(WritePermit::begin(&state.inner).is_some(), "the store is writable again after it");
}

fn remote(path: &str, size: Option<u64>, sha256: Option<&str>) -> RemoteFile {
    RemoteFile { path: path.into(), url: String::new(), size, sha256: sha256.map(str::to_string) }
}

fn spec() -> ModelSpec {
    ModelSpec { repo: "org/m".into(), quant: None }
}

#[test]
fn a_pull_of_unknown_size_or_over_the_cap_is_refused_before_a_byte_moves() {
    let known = checked_total(&spec(), &[remote("a.gguf", Some(10), Some("aa"))]).unwrap();
    assert_eq!(known, 10);
    let unknown = checked_total(&spec(), &[remote("a.gguf", None, None)]).expect_err("no size");
    assert!(matches!(&unknown, ApiError::Upstream(_)), "{}", unknown.message());
    assert!(unknown.message().contains("no size"), "{}", unknown.message());
    let over = checked_total(&spec(), &[remote("a.gguf", Some(MAX_PULL_BYTES), None), remote("b.gguf", Some(1), None)])
        .expect_err("over the cap");
    assert!(matches!(&over, ApiError::Forbidden(_)), "{}", over.message());
    assert!(over.message().contains("pull cap"), "{}", over.message());
}

#[test]
fn verified_is_true_only_when_every_file_has_a_digest() {
    assert!(hf::all_have_digests(&[remote("a.gguf", Some(1), Some("aa"))]));
    assert!(!hf::all_have_digests(&[remote("a.gguf", Some(1), Some("aa")), remote("b.gguf", Some(1), None)]));
}

#[test]
fn regression_store_errors_are_classified_by_type_never_by_their_words() {
    // regression: a full disk said "download <url>: no space left" and was the Hub's fault,
    // and a pull another bfi process was running was a 500.
    let of = |e: StoreError| store_error(anyhow::Error::from(e).context("download https://hub/m.gguf"));
    let said = || "not found, sha256 mismatch".to_string();
    assert!(matches!(of(StoreError::Upstream(said())), ApiError::Upstream(_)));
    assert!(matches!(of(StoreError::NotFound(said())), ApiError::NotFound(_)));
    assert!(matches!(of(StoreError::Ambiguous(said())), ApiError::Conflict(_)));
    assert!(matches!(of(StoreError::Busy(said())), ApiError::Conflict(_)));
    let full = of(StoreError::NoRoom("12 bytes are free".into()));
    assert!(full.message().contains("12 bytes are free"), "{}", full.message());
    assert_eq!(full.into_response().status(), axum::http::StatusCode::INSUFFICIENT_STORAGE);

    let untyped = store_error(anyhow::anyhow!("no space left on device").context("download https://hub/m.gguf"));
    assert!(matches!(&untyped, ApiError::Generate(text) if text.contains("no space left")), "{}", untyped.message());
}

#[test]
fn regression_progress_counts_the_bytes_as_they_arrive_and_never_goes_back() {
    // regression: a file's only line came once all of it was there.
    let (a, b) = (remote("a.gguf", Some(10), None), remote("b.gguf", Some(5), None));
    let mut tally = Tally::new(15);
    let steps = [
        (Progress::Received { file: &a, held: 4 }, 4),
        // The server starts the file over.
        (Progress::Received { file: &a, held: 1 }, 4),
        (Progress::Received { file: &a, held: 9 }, 9),
        (Progress::Confirmed { file: &a }, 10),
        (Progress::Received { file: &b, held: 99 }, 15),
        (Progress::Confirmed { file: &b }, 15),
    ];
    for (progress, completed) in steps {
        let line: serde_json::Value = serde_json::from_str(&tally.line(&progress)).unwrap();
        assert_eq!((&line["completed"], &line["total"]), (&json!(completed), &json!(15)), "{line}");
        assert!(line["status"].as_str().unwrap().starts_with("downloading "), "{line}");
    }
}

#[test]
fn a_base_with_an_adapter_over_it_is_not_deleted_but_the_adapter_is() {
    let store = tempfile::tempdir().unwrap();
    crate::test_support::add_tenant_models(store.path());
    let refuse = |name: &str| {
        let found = find_in_store(store.path(), name).unwrap();
        refuse_base_with_dependents(&crate::handlers::installed_in(store.path()), &found, name)
    };
    let refused = refuse("tenant/b1").expect_err("the base stays");
    assert!(matches!(&refused, ApiError::Conflict(_)), "{}", refused.message());
    assert!(refused.message().contains("tenant/l1"), "the dependent is named: {}", refused.message());
    assert!(refuse("tenant/l1").is_ok(), "an adapter is no base");
    std::fs::write(store.path().join("m.gguf"), b"GGUF").unwrap();
    assert!(refuse("m").is_ok(), "a model nothing is over is no base");
}
