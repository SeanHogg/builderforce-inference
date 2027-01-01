use super::super::{scan_store, Unresolved};
use super::*;

/// A store with `files` of the repo `Qwen/Qwen3-GGUF`, as a pull leaves them.
fn store(files: &[&str]) -> tempfile::TempDir {
    let store = tempfile::tempdir().unwrap();
    for file in files {
        let path = store.path().join("Qwen--Qwen3-GGUF/resolve/main").join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"GGUF").unwrap();
    }
    store
}

fn name_of(file: &Path) -> String {
    file.file_name().unwrap().to_str().unwrap().to_string()
}

/// The file `name` resolves to in `store`, as a request and nothing else would; the model
/// shown by that name is the same one.
fn resolved(store: &tempfile::TempDir, name: &str) -> Option<String> {
    let scan = scan_store(store.path()).unwrap();
    let found = scan.resolve_in_store(store.path(), name).ok().map(|found| name_of(&found.path));
    assert_eq!(named_model(&scan.models, store.path(), name).map(|m| name_of(&m.path)), found, "shown as {name}");
    found
}

#[test]
fn regression_a_model_answers_to_the_name_it_was_pulled_by() {
    // regression: `org/name:quant` was looked for as `quant.gguf`, a name no repo gives its
    // files, so a model just pulled was not found by the name it was pulled by.
    let store = store(&["Qwen3-Q4_K_M.gguf", "Qwen3-Q8_0.gguf"]);
    assert_eq!(resolved(&store, "Qwen/Qwen3-GGUF:Q8_0").as_deref(), Some("Qwen3-Q8_0.gguf"));
    assert_eq!(resolved(&store, "qwen/qwen3-gguf:q4_k_m").as_deref(), Some("Qwen3-Q4_K_M.gguf"), "in any letter case");
    assert_eq!(resolved(&store, "Qwen/Qwen3-GGUF:Q4").as_deref(), Some("Qwen3-Q4_K_M.gguf"), "by the start of its quant");
    assert_eq!(resolved(&store, "Qwen/Qwen3-GGUF").as_deref(), Some("Qwen3-Q8_0.gguf"), "the one a pull picks");
    for none in ["Qwen/Qwen3-GGUF:Q2_K", "Other/Qwen3-GGUF:Q8_0", "Qwen/Qwen3-GGUF/x", "/Qwen3-GGUF", "tenant/Qwen3-GGUF"] {
        assert_eq!(resolved(&store, none), None, "{none}");
    }
}

#[test]
fn regression_an_alias_leads_to_the_pulled_model_or_the_file_it_names() {
    let store = store(&["Qwen3-Q4_K_M.gguf", "Qwen3-Q8_0.gguf"]);
    let aliases = "[aliases]\nqwen3:small = \"Qwen/Qwen3-GGUF:Q4_K_M\"\nbig = \"Qwen--Qwen3-GGUF/resolve/main/Qwen3-Q8_0.gguf\"\n";
    std::fs::write(store.path().join("aliases.toml"), aliases).unwrap();
    assert_eq!(resolved(&store, "qwen3:small").as_deref(), Some("Qwen3-Q4_K_M.gguf"));
    assert_eq!(resolved(&store, "big").as_deref(), Some("Qwen3-Q8_0.gguf"));
    let missing = scan_store(store.path()).unwrap().resolve_in_store(store.path(), "qwen3:large");
    assert!(matches!(missing, Err(Unresolved::NotFound(_))), "{missing:?}");
}

#[test]
fn regression_an_alias_that_is_also_a_models_name_shows_the_model_it_runs() {
    // regression: the listed model was shown, while the alias's file ran.
    let store = store(&["Qwen3-Q4_K_M.gguf", "Qwen3-Q8_0.gguf"]);
    for (target, runs) in [
        ("Qwen--Qwen3-GGUF/resolve/main/Qwen3-Q8_0.gguf", "Qwen3-Q8_0.gguf"),
        ("Qwen/Qwen3-GGUF:Q8_0", "Qwen3-Q4_K_M.gguf"),
        ("gone.gguf", "Qwen3-Q4_K_M.gguf"),
    ] {
        std::fs::write(store.path().join("aliases.toml"), format!("[aliases]\nQwen3-Q4_K_M = \"{target}\"\n")).unwrap();
        assert_eq!(resolved(&store, "Qwen3-Q4_K_M").as_deref(), Some(runs), "{target}");
    }
}

#[test]
fn regression_a_quant_is_a_word_of_the_name_never_the_end_of_another() {
    // regression: `:F16` found, and deleted, the BF16 model.
    let (f16, bf16) = ("m-f16.gguf", "m-BF16.gguf");
    let asked = "Qwen/Qwen3-GGUF:F16";
    assert_eq!(resolved(&store(&[f16]), asked).as_deref(), Some(f16));
    assert_eq!(resolved(&store(&[bf16]), asked), None);
    assert_eq!(resolved(&store(&[f16, bf16]), asked).as_deref(), Some(f16));
    assert_eq!(resolved(&store(&[f16, bf16]), "Qwen/Qwen3-GGUF:BF16").as_deref(), Some(bf16));
}

#[test]
fn the_exact_quant_comes_before_a_longer_one() {
    let store = store(&["m-Q4_0.gguf", "a-longer-name-Q4.gguf"]);
    assert_eq!(resolved(&store, "Qwen/Qwen3-GGUF:Q4").as_deref(), Some("a-longer-name-Q4.gguf"));
}

#[test]
fn regression_the_hub_pick_names_the_quant_as_a_word_when_a_file_does() {
    // regression: the shortest name won, so a pull of F16 took BF16.
    assert_eq!(pick(&["BF16.gguf", "model-F16.gguf"], Some("F16")).as_deref(), Some("model-F16.gguf"));
    assert_eq!(pick(&["model-F16.gguf"], Some("F16")).as_deref(), Some("model-F16.gguf"));
    assert_eq!(pick(&["BF16.gguf"], Some("F16")), None, "never another quant");
}

#[test]
fn regression_the_hub_pick_is_the_exact_quant_and_never_a_projector() {
    assert_eq!(pick(&["m-Q4_0.gguf", "a-longer-name-Q4.gguf"], Some("Q4")).as_deref(), Some("a-longer-name-Q4.gguf"));
    // regression: a projector's short name won, and no engine loads one.
    for quant in [Some("F16"), None] {
        assert_eq!(pick(&["mmproj-F16.gguf", "a-longer-name-F16.gguf"], quant).as_deref(), Some("a-longer-name-F16.gguf"));
        assert_eq!(pick(&["mmproj-F16.gguf"], quant), None);
    }
}

/// What a pull of `quant` picks of a repo's `paths`.
fn pick(paths: &[&str], quant: Option<&str>) -> Option<String> {
    let paths: Vec<String> = paths.iter().map(ToString::to_string).collect();
    match_quant_file(&paths, quant).map(str::to_string)
}

#[test]
fn regression_a_quant_that_only_the_repos_folder_names_finds_its_file() {
    let store = store(&["Q4_K_M/model.gguf", "gguf/Q8_0/model.gguf"]);
    let scan = scan_store(store.path()).unwrap();
    for (quant, folder) in [("Q4", "Q4_K_M"), ("Q8_0", "Q8_0")] {
        let found = scan.resolve_in_store(store.path(), &format!("Qwen/Qwen3-GGUF:{quant}")).unwrap().path;
        assert_eq!(name_of(found.parent().unwrap()), folder);
    }
}

#[test]
fn a_model_in_parts_is_found_by_its_first_and_a_file_of_another_layout_is_not() {
    let store = store(&["Qwen3-Q4_K_M-00001-of-00002.gguf", "Qwen3-Q4_K_M-00002-of-00002.gguf"]);
    assert_eq!(resolved(&store, "Qwen/Qwen3-GGUF:Q4_K_M").as_deref(), Some("Qwen3-Q4_K_M-00001-of-00002.gguf"));
    assert_eq!(below_main(Path::new("s/Qwen--Qwen3-GGUF/Qwen3-Q4_K_M.gguf"), "Qwen--Qwen3-GGUF"), None, "not a pull's layout");
}
