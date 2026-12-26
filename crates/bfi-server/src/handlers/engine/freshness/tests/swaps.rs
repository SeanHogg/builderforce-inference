//! A model replaced as its installer does it, between requests and during a load, and the
//! memory of the engine it replaces.

use super::*;

const NEW: [(&str, &str); 2] = [("adapter_config.json", r#"{"r":16}"#), ("adapter_model.safetensors", "lora two, longer")];

/// The steps of BuilderForce's `tenantStaging.ts` `publish()` for the artifact folder `dir`:
/// the old manifest is moved aside, each staged file is renamed over its place, the new
/// manifest is renamed in last. `between` runs after every step but the last.
fn publish(dir: &Path, manifest: &str, files: &[(&str, &str)], mut between: impl FnMut()) {
    let staged = dir.join(".staged");
    for (path, text) in files {
        write(&staged.join(path), text);
    }
    std::fs::rename(dir.join(MANIFEST_FILE), staged.join("previous.staged")).unwrap();
    between();
    for (path, _) in files {
        std::fs::rename(staged.join(path), dir.join(path)).unwrap();
        between();
    }
    let part = dir.join("manifest.json.part-1-a");
    write(&part, manifest);
    std::fs::rename(&part, dir.join(MANIFEST_FILE)).unwrap();
    std::fs::remove_dir_all(&staged).unwrap();
}

#[test]
fn regression_a_model_is_not_served_while_its_installer_swaps_it_and_is_the_new_one_after() {
    let store = Store::new();
    store.install("base", "gguf", None, &[("model.gguf", "tenant one")]);
    let lora = store.install_adapter();
    assert_eq!(store.served("tenant/lora"), 1);
    let mut refused = 0;
    publish(&lora, &manifest_of("lora", "lora-adapter", Some("base"), &NEW), &NEW, || {
        assert!(matches!(store.ask("tenant/lora"), Err(ApiError::NotFound(_))));
        refused += 1;
    });
    assert_eq!((refused, store.loads.borrow().len()), (3, 1), "no half-swapped load");
    assert_eq!(store.served("tenant/lora"), 2);
    assert_eq!((store.last_read(1), store.last_read(2)), (NEW[0].1.into(), NEW[1].1.into()));
    assert_eq!(store.served("tenant/lora"), 2);
}

#[test]
fn regression_an_adapter_swapped_between_its_two_files_never_answers_mixed() {
    let store = Store::new();
    store.install("base", "gguf", None, &[("model.gguf", "tenant one")]);
    let lora = store.install_adapter();
    let manifest = manifest_of("lora", "lora-adapter", Some("base"), &NEW);
    *store.after_config.borrow_mut() = Some(Box::new(move || publish(&lora, &manifest, &NEW, || {})));
    assert_eq!(store.served("tenant/lora"), 2, "the mixed load is not the one that answers");
    assert_eq!(store.loads.borrow()[0][1..], [CONFIG, NEW[1].1], "it was mixed");
    assert_eq!((store.last_read(1), store.last_read(2)), (NEW[0].1.into(), NEW[1].1.into()));
    assert_eq!(store.served("tenant/lora"), 2);
}

#[test]
fn a_load_that_fails_because_its_file_was_replaced_is_tried_once_more() {
    let store = Store::new();
    let gguf = store.gguf();
    *store.after_read.borrow_mut() = Some(Box::new(move || write(&gguf, "weights two, longer")));
    store.fail_next.set(true);
    assert_eq!((store.served("q"), store.last_read(0)), (2, "weights two, longer".into()));
    // One that fails over unchanged files is not.
    write(&store.gguf(), "weights three, longer still");
    store.fail_next.set(true);
    assert!(matches!(store.ask("q"), Err(ApiError::NoModel)));
    assert_eq!(store.loads.borrow().len(), 3);
}

#[test]
fn regression_a_file_replaced_again_during_the_second_load_is_logged_and_loaded_by_the_next_request() {
    // regression: the second replacement was silent. The log is the process's stderr, so the
    // scenario runs in a process of its own: this very test, told so by the variable.
    const SCENARIO: &str = "BFI_TEST_REPLACED_TWICE";
    if std::env::var_os(SCENARIO).is_some() {
        let store = Store::new();
        store.replacements.replace(vec!["weights three, longer still", "weights two, longer"]);
        assert_eq!((store.served("q"), store.last_read(0)), (2, "weights two, longer".into()), "loaded once more only");
        assert_eq!((store.served("q"), store.last_read(0)), (3, "weights three, longer still".into()));
        assert_eq!(store.served("q"), 3);
        return;
    }
    let name = std::thread::current().name().expect("the test's name").to_string();
    let run = std::process::Command::new(std::env::current_exe().unwrap())
        .args([&name, "--exact", "--nocapture"])
        .env(SCENARIO, "1")
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{log}");
    assert_eq!(log.matches("its files changed while it loaded").count(), 2, "{log}");
    assert!(log.contains("the next request loads it again"), "{log}");
}

#[test]
fn regression_an_outdated_engine_is_dropped_before_its_replacement_loads() {
    // regression: both were in memory at once, so where one fits every retry failed.
    let store = Store::new();
    store.served("q");
    write(&store.gguf(), "weights two, longer");
    store.fail_next.set(true);
    assert!(matches!(store.ask("q"), Err(ApiError::NoModel)));
    assert!(!store.loaded_beside.get(), "the first engine is gone, and no longer published");
    assert!(store.state.inner.published.read().is_none(), "nor published by the failed load");
    assert!(matches!(store.ask(""), Err(ApiError::NoModel)), "nothing is loaded");
    assert_eq!(store.served("q"), 3);
    assert_eq!(store.state.inner.published.read().as_ref().map(|p| p.name.clone()).as_deref(), Some("q"));
}

#[test]
fn regression_an_outdated_engine_is_dropped_whatever_name_asks_first() {
    // regression: by a name it did not answer to yet, the new file loaded beside the old.
    let store = Store::new();
    store.served("q");
    write(&store.gguf(), "weights two, longer");
    assert_eq!((store.served("Q4"), store.last_read(0)), (2, "weights two, longer".into()));
    assert!(!store.loaded_beside.get(), "the engine of the replaced file is gone first");
}

#[test]
fn an_engine_that_is_not_outdated_stays_until_another_model_has_loaded() {
    let store = Store::new();
    write(&store.dir.path().join("org--m").join("Q8.gguf"), "weights Q8");
    store.served("q");
    store.fail_next.set(true);
    assert!(matches!(store.ask("Q8"), Err(ApiError::NoModel)));
    assert_eq!(store.ask("").ok().as_deref(), Some("q"), "still served");
}
