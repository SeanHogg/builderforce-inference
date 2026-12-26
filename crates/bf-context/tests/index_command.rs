//! `bf-context index <dir>`, as a user runs it.

use std::process::{Command, Output};

/// Index a folder of one file, with the embedding model `model`.
fn index(model: Option<&str>) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let code = dir.path().join("code");
    std::fs::create_dir(&code).unwrap();
    std::fs::write(code.join("a.ts"), "export function alpha() {}\n").unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_bf-context"));
    command.arg("index").arg(&code).env("BUILDERFORCE_DESKTOP_HOME", dir.path().join("data"));
    for name in ["BF_CONTEXT_EMBED_GGUF", "BF_CONTEXT_EMBED_MODEL"] {
        match model {
            Some(model) => command.env(name, model),
            None => command.env_remove(name),
        };
    }
    command.output().unwrap()
}

#[test]
fn it_prints_the_status_of_an_index_that_is_done() {
    let out = index(None);
    assert!(out.status.success(), "{out:?}");
    let status: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!((&status["chunks"], &status["embeddingsEnabled"]), (&1.into(), &false.into()));
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_a_model_that_cannot_be_read_ends_it_with_an_error() {
    // regression: the exit code was 0.
    let out = index(Some("no-such-model.gguf"));
    assert!(!out.status.success(), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("indexed without embeddings"), "{out:?}");
    let status: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!((&status["chunks"], &status["embedded"]), (&1.into(), &0.into()));
}
