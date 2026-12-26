//! `bf-context index <dir>` and `remove <dir>`, as a user runs them.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

#[cfg(feature = "embeddings")]
#[path = "../../bfi-engine/tests/toy/mod.rs"]
mod toy;

/// A folder with code of one file, and room for the service's own files beside it.
fn home() -> tempfile::TempDir {
    let home = tempfile::tempdir().unwrap();
    std::fs::create_dir(home.path().join("code")).unwrap();
    std::fs::write(home.path().join("code/a.ts"), "export function alpha() {}\n").unwrap();
    home
}

/// Run `bf-context <what> <the code>` with the embedding model `model`, and no service.
fn run(home: &Path, what: &str, model: Option<&Path>) -> Output {
    run_with(home, what, &[], model)
}

/// The same, with more arguments after the folder.
fn run_with(home: &Path, what: &str, more: &[&str], model: Option<&Path>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_bf-context"));
    command.arg(what).arg(home.join("code")).args(more);
    command.env("BUILDERFORCE_DESKTOP_HOME", home.join("data")).env("BUILDERFORCE_DESKTOP_DISCOVERY", home.join("none.json"));
    command.env_remove("BF_CONTEXT_EMBED_GGUF").env("BF_CONTEXT_EMBED_MODEL", "a-model");
    if let Some(model) = model {
        command.env("BF_CONTEXT_EMBED_GGUF", model);
    }
    command.output().unwrap()
}

fn json(out: &Output) -> serde_json::Value {
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{e}: {out:?}"))
}

/// Two other workspaces on the saved list: one of them on a drive that is not there now.
fn save_two_others(home: &Path) -> [PathBuf; 2] {
    let others = ["other", "unplugged"].map(|name| home.join(name));
    std::fs::create_dir(&others[0]).unwrap();
    std::fs::create_dir(home.join("data")).unwrap();
    std::fs::write(home.join("data/workspaces.json"), serde_json::to_string(&others).unwrap()).unwrap();
    others
}

fn saved(home: &Path) -> Vec<PathBuf> {
    serde_json::from_slice(&std::fs::read(home.join("data/workspaces.json")).unwrap()).unwrap()
}

#[test]
fn regression_indexing_a_folder_keeps_the_other_workspaces_on_the_list() {
    // regression: the list was replaced by the one workspace that the command had open.
    let home = home();
    let others = save_two_others(home.path());
    for _ in 0..2 {
        assert!(run(home.path(), "index", None).status.success());
        let saved = saved(home.path());
        assert!(saved.len() == 3 && saved.starts_with(&others) && saved[2].ends_with("code"), "{saved:?}");
    }
}

#[test]
fn regression_a_list_that_cannot_be_changed_is_reported() {
    // regression: a failure to write it was not told.
    let home = home();
    // A folder in its place, which no process can read or replace.
    std::fs::create_dir_all(home.path().join("data/workspaces.json")).unwrap();
    let out = run(home.path(), "index", None);
    assert!(String::from_utf8_lossy(&out.stderr).contains("not resumed with the next start"), "{out:?}");
}

#[test]
fn regression_a_damaged_list_that_is_replaced_says_what_that_means() {
    // regression: both lists said that the open workspaces were kept.
    let home = home();
    for (what, list, meaning) in [
        ("index", "workspaces", "no longer resumed until they are opened again"),
        ("remove", "removed-workspaces", "earlier removals had to leave"),
    ] {
        std::fs::create_dir_all(home.path().join("data")).unwrap();
        std::fs::write(home.path().join(format!("data/{list}.json")), "no list").unwrap();
        let out = run(home.path(), what, None);
        let told = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && told.contains(meaning), "{out:?}");
        assert!(told.contains(&format!("{list}.damaged-")), "{out:?}");
    }
}

#[test]
fn regression_a_damaged_list_is_reported_once_and_not_for_each_workspace() {
    // regression: each workspace was said to stay on a list that nobody could read.
    let home = home();
    save_two_others(home.path());
    assert!(run(home.path(), "index", None).status.success());
    std::fs::write(home.path().join("data/removed-workspaces.json"), "no list").unwrap();
    // It opens the saved workspaces first.
    let out = run(home.path(), "remove", None);
    let told = String::from_utf8_lossy(&out.stderr);
    assert_eq!(told.matches("is damaged; repair it").count(), 1, "{told}");
    assert!(told.contains("is not known") && !told.contains("stays on the list"), "{told}");
}

#[test]
fn regression_a_removal_that_finds_no_index_says_which_path_it_looked_for() {
    // regression: it only printed `"removed": false`.
    let home = home();
    std::fs::remove_dir_all(home.path().join("code")).unwrap();
    let out = run(home.path(), "remove", None);
    let told = String::from_utf8_lossy(&out.stderr);
    assert!(told.contains("nothing was removed") && told.contains(json(&out)["root"].as_str().unwrap()), "{out:?}");
}

#[test]
fn regression_removing_a_workspace_takes_only_that_one_off_the_list() {
    // regression: a workspace whose folder was not there was forgotten too.
    let home = home();
    let others = save_two_others(home.path());
    assert!(run(home.path(), "index", None).status.success());
    let out = run(home.path(), "remove", None);
    assert!(out.status.success(), "{out:?}");
    let left = saved(home.path());
    assert!(others.iter().all(|other| left.contains(other)), "{left:?}");
    assert!(!left.iter().any(|root| root.ends_with("code")), "{left:?}");
}

#[test]
fn it_prints_the_status_of_an_index_that_is_done() {
    let out = run(home().path(), "index", None);
    assert!(out.status.success(), "{out:?}");
    let status = json(&out);
    assert_eq!((&status["chunks"], &status["embeddingsEnabled"]), (&1.into(), &false.into()));
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_a_model_that_cannot_be_read_ends_it_with_an_error() {
    // regression: the exit code was 0.
    let out = run(home().path(), "index", Some(Path::new("no-such-model.gguf")));
    assert!(!out.status.success(), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("indexed without embeddings"), "{out:?}");
    let status = json(&out);
    assert_eq!((&status["chunks"], &status["embedded"]), (&1.into(), &0.into()));
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_a_search_without_its_model_finds_by_keywords_and_says_so() {
    // regression: the answer looked like any other; only the service's health named the model.
    let home = home();
    assert!(run(home.path(), "index", None).status.success());
    let search = |model| {
        let out = run_with(home.path(), "search", &["alpha"], model);
        assert!(out.status.success(), "{out:?}");
        let answer = json(&out);
        assert_eq!(answer["results"][0]["path"], "a.ts");
        answer["notice"].clone()
    };
    let missing = search(Some(Path::new("no-such-model.gguf")));
    assert!(missing.as_str().is_some_and(|n| n.starts_with("searched by keywords only: ")), "{missing}");

    let model = home.path().join("toy.gguf");
    std::fs::write(&model, toy::gguf()).unwrap();
    assert!(search(Some(&model)).is_null(), "a model that is there");
    assert!(search(None).is_null(), "no model is wanted");
}

#[cfg(feature = "embeddings")]
#[test]
fn a_model_that_works_has_embedded_everything_when_it_ends() {
    let home = home();
    let model = home.path().join("toy.gguf");
    std::fs::write(&model, toy::gguf()).unwrap();
    let out = run(home.path(), "index", Some(&model));
    assert!(out.status.success(), "{out:?}");
    let status = json(&out);
    assert_eq!((&status["chunks"], &status["embedded"]), (&1.into(), &1.into()));
}

#[test]
fn removing_a_workspace_deletes_its_index() {
    let home = home();
    assert!(run(home.path(), "index", None).status.success());
    let indexes = || std::fs::read_dir(home.path().join("data/indexes")).unwrap().count();
    assert!(indexes() > 0);
    let removed = || {
        let out = run(home.path(), "remove", None);
        assert!(out.status.success(), "{out:?}");
        json(&out)["removed"].clone()
    };
    assert_eq!((removed(), indexes()), (true.into(), 0));
    assert_eq!(removed(), false);
}
