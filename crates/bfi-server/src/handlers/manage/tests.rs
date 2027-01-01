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
    assert!(verified(&[remote("a.gguf", Some(1), Some("aa"))]));
    assert!(!verified(&[remote("a.gguf", Some(1), Some("aa")), remote("b.gguf", Some(1), None)]));
}

#[test]
fn pull_and_delete_errors_are_classified() {
    let digest = pull_error(anyhow::anyhow!("sha256 mismatch for /store/m.gguf: got aa, expected bb; pull again to restart it"));
    assert!(matches!(digest, ApiError::Upstream(_)), "{}", digest.message());
    let hub = pull_error(anyhow::anyhow!("Hugging Face HTTP 404 for org/m"));
    assert!(matches!(hub, ApiError::Upstream(_)));
    let disk = pull_error(anyhow::anyhow!("rename a to b: no space left on device"));
    assert!(matches!(disk, ApiError::Generate(_)));

    let missing = delete_error(anyhow::anyhow!("model not found in store: ghost"));
    assert!(matches!(missing, ApiError::NotFound(_)));
    let several = delete_error(anyhow::anyhow!("2 models in the store are named m, and none is removed; bfi rm the path of one:\n  /a\n  /b"));
    assert!(matches!(several, ApiError::Conflict(_)));
}

/// A tenant fixture: a base and an adapter over it, each a manifest and its files.
fn tenant_store() -> tempfile::TempDir {
    let manifest = |id: &str, format: &str, extra: &str| {
        format!(r#"{{"id":"{id}","tenantId":1,"format":"{format}","architecture":"qwen3","license":"mit"{extra}}}"#)
    };
    let gguf_files = r#","files":[{"path":"model.gguf","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":4}]"#;
    let adapter_files = r#","adapterOf":"b1","files":[{"path":"adapter_config.json","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":7},{"path":"adapter_model.safetensors","sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","bytes":1}]"#;
    let dir = tempfile::tempdir().unwrap();
    for (id, format, extra, files) in [
        ("b1", "gguf", gguf_files, vec![("model.gguf", &b"GGUF"[..])]),
        ("l1", "lora-adapter", adapter_files, vec![("adapter_config.json", br#"{"r":8}"#), ("adapter_model.safetensors", b"x")]),
    ] {
        let art = dir.path().join("tenant").join(id);
        std::fs::create_dir_all(&art).unwrap();
        std::fs::write(art.join("manifest.json"), manifest(id, format, extra)).unwrap();
        for (file, bytes) in files {
            std::fs::write(art.join(file), bytes).unwrap();
        }
    }
    dir
}

#[test]
fn a_base_with_an_adapter_over_it_is_not_deleted_but_the_adapter_is() {
    let store = tenant_store();
    let refused = refuse_base_with_dependents(store.path(), "tenant/b1").expect_err("the base stays");
    assert!(matches!(&refused, ApiError::Conflict(_)), "{}", refused.message());
    assert!(refused.message().contains("tenant/l1"), "the dependent is named: {}", refused.message());
    assert!(refuse_base_with_dependents(store.path(), "tenant/l1").is_ok(), "an adapter is no base");
    assert!(refuse_base_with_dependents(store.path(), "m").is_ok(), "a plain name is no base");
}
