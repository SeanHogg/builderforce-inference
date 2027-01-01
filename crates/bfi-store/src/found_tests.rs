//! `bfi rm` and a server's delete by the name a model was pulled by, and what a model found
//! holds.

use super::*;

const Q4: &str = "Org--M-GGUF/resolve/main/m-Q4_K_M.gguf";
const Q8_FIRST: &str = "Org--M-GGUF/resolve/main/m-Q8_0-00001-of-00002.gguf";
const Q8_SECOND: &str = "Org--M-GGUF/resolve/main/m-Q8_0-00002-of-00002.gguf";

/// A store with two quants of `Org/M-GGUF`, one of them in two parts.
fn store() -> tempfile::TempDir {
    store_of(&[Q4, Q8_FIRST, Q8_SECOND])
}

fn store_of(files: &[&str]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for file in files {
        let path = dir.path().join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"GGUF").unwrap();
    }
    dir
}

/// Which of the store's files are there.
fn there(store: &tempfile::TempDir) -> [bool; 3] {
    [Q4, Q8_FIRST, Q8_SECOND].map(|file| store.path().join(file).exists())
}

#[test]
fn regression_a_model_is_removed_by_the_name_it_was_pulled_by() {
    // regression: `bfi rm org/name:quant`, and a delete by it, found no model.
    let store = store();
    remove_from_store(store.path(), "org/m-gguf:q8_0").unwrap();
    assert_eq!(there(&store), [true, false, false], "every part of it, and no other model");
    remove_from_store(store.path(), "Org/M-GGUF").expect("one model is left of the repo");
    assert_eq!(there(&store), [false; 3]);
}

#[test]
fn regression_a_model_is_removed_by_an_alias_of_what_it_was_pulled_by() {
    let store = store();
    fs::write(store.path().join("aliases.toml"), "[aliases]\nsmall = \"Org/M-GGUF:Q4_K_M\"\n").unwrap();
    remove_from_store(store.path(), "small").unwrap();
    assert_eq!(there(&store), [false, true, true]);
}

#[test]
fn regression_a_model_is_removed_by_an_alias_of_its_file() {
    let store = store();
    let aliases = format!("[aliases]\nbig = \"{Q8_FIRST}\"\nout = \"../elsewhere.gguf\"\ntheirs = \"tenant/b1/model.gguf\"\n");
    fs::write(store.path().join("aliases.toml"), aliases).unwrap();
    let tenants = store.path().join("tenant").join("b1").join("model.gguf");
    fs::create_dir_all(tenants.parent().unwrap()).unwrap();
    fs::write(&tenants, b"GGUF").unwrap();
    for none in ["out", "theirs"] {
        let missing = find_in_store(store.path(), none).unwrap_err();
        assert!(matches!(StoreError::in_chain(&missing), Some(StoreError::NotFound(_))), "{missing:?}");
    }
    remove_from_store(store.path(), "big").unwrap();
    assert_eq!(there(&store), [true, false, false]);
    assert!(tenants.exists());
}

#[test]
fn regression_a_name_that_is_another_models_alias_removes_neither() {
    // regression: the alias was read only when no model had the name, in any letter case, so a
    // delete removed a model that the name never runs.
    const FOO: &str = "a--x/Foo.gguf";
    for target in [Q4, "Org/M-GGUF:Q4"] {
        let store = store_of(&[FOO, Q4]);
        fs::write(store.path().join("aliases.toml"), format!("[aliases]\nfoo = \"{target}\"\nFoo = \"{target}\"\n")).unwrap();
        for name in ["foo", "Foo"] {
            let both = find_in_store(store.path(), name).unwrap_err();
            assert!(matches!(StoreError::in_chain(&both), Some(StoreError::Ambiguous(_))), "{name} of {target}: {both:?}");
            assert_eq!(both.to_string().lines().count(), 3, "a path for each: {both}");
        }
        let path = store.path().join(FOO);
        assert_eq!(remove_from_store(store.path(), path.to_str().unwrap()).unwrap(), path, "its path is its own");
        assert!(store.path().join(Q4).exists());
    }
}

#[test]
fn an_alias_of_the_model_of_that_name_or_of_nothing_leaves_it_the_only_one() {
    for target in ["a--x/foo.gguf", "gone.gguf", "Org/Gone:Q4"] {
        let store = store_of(&["a--x/foo.gguf", Q4]);
        fs::write(store.path().join("aliases.toml"), format!("[aliases]\nfoo = \"{target}\"\n")).unwrap();
        assert_eq!(remove_from_store(store.path(), "foo").unwrap(), store.path().join("a--x/foo.gguf"), "{target}");
        assert!(store.path().join(Q4).exists());
    }
}

#[test]
fn regression_an_alias_of_nothing_removes_no_model_of_another_letter_case() {
    // regression: a delete of `mistral`, which runs nothing, removed `Mistral.gguf`.
    const MISTRAL: &str = "a--x/Mistral.gguf";
    let store = store_of(&[MISTRAL]);
    let aliases = "[aliases]\nmistral = \"Org/Gone:Q4\"\nMistral = \"Org/Gone:Q4\"\n";
    fs::write(store.path().join("aliases.toml"), aliases).unwrap();
    let missing = find_in_store(store.path(), "mistral").unwrap_err();
    assert!(matches!(StoreError::in_chain(&missing), Some(StoreError::NotFound(_))), "{missing:?}");
    assert_eq!(remove_from_store(store.path(), "Mistral").unwrap(), store.path().join(MISTRAL), "its exact name");
}

#[test]
fn regression_an_alias_named_as_another_model_was_pulled_or_as_its_path_removes_neither() {
    // regression: only what the alias stands for was read, so a delete removed that model where
    // the name runs the other.
    const OTHER: &str = "Other--N/resolve/main/n-Q4_K_M.gguf";
    for name in ["Org/M-GGUF:Q4_K_M", Q4] {
        let store = store_of(&[Q4, OTHER]);
        let alias_to = |target: &str| {
            fs::write(store.path().join("aliases.toml"), format!("[aliases]\n\"{name}\" = \"{target}\"\n")).unwrap();
        };
        alias_to("Other/N:Q4_K_M");
        let both = find_in_store(store.path(), name).unwrap_err();
        assert!(matches!(StoreError::in_chain(&both), Some(StoreError::Ambiguous(_))), "{name}: {both:?}");
        // Both readings lead to the one model, or only the name's own does.
        for target in [Q4, "Org/Gone:Q4"] {
            alias_to(target);
            assert!(find_in_store(store.path(), name).unwrap().holds(&store.path().join(Q4)), "{name} of {target}");
        }
    }
}

#[test]
fn regression_a_removal_by_quant_takes_that_word_and_the_exact_one_first() {
    // regression: a delete of `:F16` removed the BF16 model when it was the only one.
    const F16: &str = "Org--M-GGUF/resolve/main/m-F16.gguf";
    const BF16: &str = "Org--M-GGUF/resolve/main/m-BF16.gguf";
    assert!(find_in_store(store_of(&[BF16]).path(), "Org/M-GGUF:F16").is_err());
    for files in [&[F16][..], &[F16, BF16]] {
        let store = store_of(files);
        assert_eq!(remove_from_store(store.path(), "Org/M-GGUF:F16").unwrap(), store.path().join(F16));
        assert_eq!(store.path().join(BF16).exists(), files.len() == 2);
    }
    // The model that the name runs, not one whose quant only starts with it.
    let exact = "Org--M-GGUF/resolve/main/m-Q4.gguf";
    let store = store_of(&[Q4, exact]);
    assert_eq!(remove_from_store(store.path(), "Org/M-GGUF:Q4").unwrap(), store.path().join(exact));
}

#[test]
fn a_repo_with_two_models_pulled_and_a_name_of_none_are_told_apart() {
    let store = store();
    let several = find_in_store(store.path(), "Org/M-GGUF").unwrap_err();
    assert!(matches!(StoreError::in_chain(&several), Some(StoreError::Ambiguous(_))), "{several:?}");
    assert_eq!(several.to_string().lines().count(), 3, "a path for each: {several}");
    for none in ["Org/M-GGUF:Q2_K", "Org/Other", "ghost"] {
        let missing = find_in_store(store.path(), none).unwrap_err();
        assert!(matches!(StoreError::in_chain(&missing), Some(StoreError::NotFound(_))), "{missing:?}");
    }
    assert_eq!(there(&store), [true; 3]);
}

#[test]
fn a_model_found_holds_each_of_its_files_however_the_path_is_written() {
    let store = store();
    let found = find_in_store(store.path(), "Org/M-GGUF:Q8_0").unwrap();
    assert!(found.holds(&store.path().join(Q8_FIRST)) && found.holds(&store.path().join(Q8_SECOND)));
    assert!(found.holds(&store.path().join("Org--M-GGUF/../").join(Q8_SECOND)));
    assert!(!found.holds(&store.path().join(Q4)) && !found.holds(store.path()));

    // An artifact holds what is in its directory.
    let artifact = store.path().join("tenant").join("b1");
    fs::create_dir_all(&artifact).unwrap();
    fs::write(artifact.join("manifest.json"), b"{not json").unwrap();
    fs::write(artifact.join("model.gguf"), b"GGUF").unwrap();
    let found = find_in_store(store.path(), "tenant/b1").unwrap();
    assert!(found.holds(&artifact.join("model.gguf")) && !found.holds(&store.path().join(Q4)));
}
