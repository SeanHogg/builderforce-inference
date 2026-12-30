//! A model in several files is the same model only while all of them are the same.

use super::*;

const FIRST: &str = "big-00001-of-00002.gguf";
const SECOND: &str = "big-00002-of-00002.gguf";

/// Write a model of two parts in `folder`: the paths of both.
fn two_parts(folder: &Path) -> [PathBuf; 2] {
    let parts = [FIRST, SECOND].map(|part| folder.join(part));
    write(&parts[0], "part one");
    write(&parts[1], "part two");
    parts
}

#[test]
fn regression_a_replaced_later_part_is_noticed_as_a_changed_model() {
    // regression: only the file the model is opened by was stamped.
    let store = Store::new();
    let [first, second] = two_parts(&store.dir.path().join("org--big"));
    assert_eq!((store.served("big"), store.served("big"), store.last_read(0)), (1, 1, "part one".into()));
    let by_path = format!("org--big/{FIRST}");
    assert_eq!(store.served(&by_path), 1, "the same files by another name");
    rewrite_later(&second, "part 2wo");
    assert_eq!((store.served("big"), store.served("big")), (2, 2), "loaded again, once");
    rewrite_later(&first, "part 1ne");
    assert_eq!((store.served(&by_path), store.last_read(0)), (3, "part 1ne".into()));

    std::fs::remove_file(&second).unwrap();
    assert!(matches!(store.ask("big"), Err(ApiError::NoModel)), "a part is missing");
    write(&second, "part two, longer");
    assert_eq!(store.served("big"), 4);
}

#[test]
fn a_replaced_part_of_a_tenant_model_is_loaded_again() {
    let store = Store::new();
    let dir = store.install("base", "gguf", None, &[(SECOND, "part two"), (FIRST, "part one")]);
    assert_eq!((store.served("tenant/base"), store.served("tenant/base"), store.last_read(0)), (1, 1, "part one".into()));
    rewrite_later(&dir.join(SECOND), "part 2wo");
    assert_eq!((store.served("tenant/base"), store.served("tenant/base")), (2, 2));
}

#[test]
fn a_configured_model_and_its_draft_follow_each_of_their_parts() {
    let dir = tempfile::tempdir().unwrap();
    let [model, model_second] = two_parts(&dir.path().join("model"));
    let [draft, draft_second] = two_parts(&dir.path().join("draft"));
    let engine = EngineOptions { spec_draft: Some(SpecDraft { path: draft, draft_len: 4 }), ..EngineOptions::default() };
    let store = Store::serving(ServerConfig { model_path: Some(model), engine, ..ServerConfig::default() });
    assert_eq!(store.ask("").ok().as_deref(), Some("big"), "named without the part's numbers");
    assert_eq!(store.served(""), 1);
    rewrite_later(&draft_second, "part 2wo");
    assert_eq!((store.served(""), store.served("")), (2, 2));
    rewrite_later(&model_second, "part 2wo");
    assert_eq!((store.served(""), store.served("")), (3, 3));
}
