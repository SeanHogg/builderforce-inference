//! `bfi rm` where several models of the store have one name: never the wrong one. And `bfi ls`,
//! which tells them apart.

use super::*;

/// A store of `files`, each a path in it.
fn store(files: &[&str]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for file in files {
        let path = dir.path().join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"GGUF").unwrap();
    }
    dir
}

/// Those of `files` that are still in `store`.
fn left<'a>(store: &tempfile::TempDir, files: &[&'a str]) -> Vec<&'a str> {
    files.iter().copied().filter(|file| store.path().join(file).exists()).collect()
}

/// `bfi rm m` removes none of `files`, and names each path of `choices`.
fn assert_m_is_not_one_model(store: &tempfile::TempDir, files: &[&str], choices: &[&str]) {
    let err = remove_from_store(store.path(), "m").unwrap_err().to_string();
    assert_eq!(left(store, files), files, "nothing is removed");
    // As paths, not text: on Windows the two may be written with other separators.
    let mut listed: Vec<PathBuf> = err.lines().skip(1).map(|line| PathBuf::from(line.trim())).collect();
    let mut choices: Vec<PathBuf> = choices.iter().map(|choice| store.path().join(choice)).collect();
    listed.sort();
    choices.sort();
    assert_eq!(listed, choices, "{err}");
}

#[test]
fn regression_rm_of_a_name_never_takes_a_whole_model_for_the_incomplete_one() {
    // regression: the refusal of orgB's said `bfi rm m`, which removed orgA's.
    let files = ["orgA--X/m-00001-of-00002.gguf", "orgA--X/m-00002-of-00002.gguf", "orgB--X/m-00001-of-00002.gguf"];
    let store = store(&files);
    assert_m_is_not_one_model(&store, &files, &[files[0], files[2]]);
    assert!(remove_from_store(store.path(), "m-00001-of-00002.gguf").is_err(), "a file's name may be two models' too");
    assert_eq!(left(&store, &files), files);

    // What the refusal says to run removes exactly what it is about.
    let refused = scan_store(store.path()).unwrap().refused.remove(0);
    let said = refused.reason.split('"').nth(1).unwrap().to_string();
    assert_eq!(remove_from_store(store.path(), &said).unwrap(), store.path().join(files[2]));
    assert_eq!(left(&store, &files), files[..2]);
    // The name is one model's now.
    remove_from_store(store.path(), "m").unwrap();
    assert!(left(&store, &files).is_empty());
}

#[test]
fn regression_rm_of_a_name_of_a_file_and_of_parts_beside_it_removes_neither() {
    let files = ["r/m.gguf", "r/m-00001-of-00002.gguf", "r/m-00002-of-00002.gguf"];
    let whole = store(&files);
    assert_m_is_not_one_model(&whole, &files, &files[..2]);
    remove_from_store(whole.path(), "m.gguf").unwrap();
    assert_eq!(left(&whole, &files), files[1..], "a file's name picks its model");

    let whole = store(&files);
    remove_from_store(whole.path(), "m-00002-of-00002.gguf").unwrap();
    assert_eq!(left(&whole, &files), files[..1], "any part's name does");
}

#[test]
fn regression_rm_of_a_name_of_two_sets_of_parts_removes_neither() {
    let files = [
        "r/m-00001-of-00002.gguf",
        "r/m-00002-of-00002.gguf",
        "r/m-00001-of-00003.gguf",
        "r/m-00002-of-00003.gguf",
        "r/m-00003-of-00003.gguf",
    ];
    let store = store(&files);
    assert_m_is_not_one_model(&store, &files, &[files[0], files[2]]);
    let path = store.path().join(files[3]);
    remove_from_store(store.path(), path.to_str().unwrap()).unwrap();
    assert_eq!(left(&store, &files), files[..2]);
}

/// The `bfi ls` rows of `store`, each with what [`ls_line`] alone does not say of its model.
fn told_apart(store: &tempfile::TempDir) -> Vec<(PathBuf, String)> {
    let scan = scan_store(store.path()).unwrap();
    let rows = ls_lines(&scan);
    assert_eq!(rows.len(), scan.models.len());
    let more = |(m, row): (&StoreEntry, &String)| (m.path.clone(), row.strip_prefix(&ls_line(m)).unwrap().trim().to_string());
    scan.models.iter().zip(&rows).map(more).collect()
}

// Names no alias of this machine's own store has: `bfi run`'s resolution reads those too.
#[test]
fn regression_ls_tells_models_of_one_name_apart_and_says_which_one_runs() {
    // regression: the rows were the same, and none said which one `bfi run` loads.
    let two = ["a/bfi_ls_twin.gguf", "b/bfi_ls_twin.gguf"];
    let split_and_single = ["r/bfi_ls_twin-00001-of-00002.gguf", "r/bfi_ls_twin.gguf"];
    for (files, rest) in [(two, None), (split_and_single, Some("r/bfi_ls_twin-00002-of-00002.gguf"))] {
        let all: Vec<&str> = files.into_iter().chain(rest).collect();
        let store = store(&all);
        let [first, second] = files.map(|file| store.path().join(file));
        let told = told_apart(&store);
        assert_eq!(told.iter().map(|(path, _)| path).collect::<Vec<_>>(), [&first, &second], "in the same order");
        // The path as the store has it, which is what `bfi rm` and `bfi run` take.
        assert_eq!(told[0].1, format!("{}  (bfi run bfi_ls_twin loads this one)", told[0].0.display()));
        assert_eq!(told[1].1, told[1].0.display().to_string());
        assert_eq!(scan_store(store.path()).unwrap().resolve("bfi_ls_twin").unwrap().path, first);
        assert_eq!(remove_from_store(store.path(), &told[1].1).unwrap(), second);
        assert_eq!(told_apart(&store), [(first, String::new())], "one of its name again");
    }
}

#[test]
fn names_that_differ_in_letter_case_are_told_apart_and_each_runs_its_own() {
    let store = store(&["a/bfi_ls_Case.gguf", "b/bfi_ls_case-00001-of-00002.gguf", "b/bfi_ls_case-00002-of-00002.gguf"]);
    for (path, more) in told_apart(&store) {
        let name = bfi_gguf::model_name(&path).unwrap();
        assert_eq!(more, format!("{}  (bfi run {name} loads this one)", path.display()));
        assert!(remove_from_store(store.path(), &name).is_err(), "{name}");
    }
}

#[test]
fn ls_of_names_that_occur_once_is_a_row_of_name_and_size_each() {
    let store = store(&["r/one.gguf", "r/two-00001-of-00002.gguf", "r/two-00002-of-00002.gguf"]);
    let rows = ls_lines(&scan_store(store.path()).unwrap());
    assert_eq!(rows, [format!("{:<32} 4 B", "one"), format!("{:<32} 8 B", "two")]);
}

#[test]
fn a_whole_model_beside_an_incomplete_one_of_its_name_has_its_path() {
    let store = store(&["a/bfi_ls_part.gguf", "b/bfi_ls_part-00001-of-00002.gguf"]);
    let [(path, more)] = <[_; 1]>::try_from(told_apart(&store)).unwrap();
    assert_eq!(more, format!("{}  (bfi run bfi_ls_part loads this one)", path.display()));
}

#[test]
fn an_incomplete_model_is_removed_by_the_path_or_name_of_any_part_that_is_there() {
    let files = ["r/m-00002-of-00003.gguf", "r/m-00003-of-00003.gguf", "r/other.gguf"];
    let by_path = |store: &tempfile::TempDir, file: &str| store.path().join(file).to_str().unwrap().to_string();
    for file in &files[..2] {
        let store_by_path = store(&files);
        remove_from_store(store_by_path.path(), &by_path(&store_by_path, file)).unwrap();
        let store_by_name = store(&files);
        remove_from_store(store_by_name.path(), file.strip_prefix("r/").unwrap()).unwrap();
        for store in [store_by_path, store_by_name] {
            assert_eq!(left(&store, &files), files[2..], "{file}");
        }
    }
}
