//! `BFI_BACKEND` is the process's, so this test has a process of its own: keep it alone here.

use bfi_core::CoreError;
use bfi_runtime::{Engine, EngineOptions};

#[test]
fn regression_a_backend_that_cannot_be_honoured_fails_the_load() {
    // regression: the engine said so on stderr and loaded on another backend.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty.gguf");
    std::fs::write(&path, bfi_gguf::writer::write_gguf(&Default::default(), &[]).unwrap()).unwrap();
    let load = || Engine::load_with(&path, EngineOptions::default()).err().expect("an empty model does not load");
    std::env::set_var("BFI_BACKEND", "garbage");
    let refused = load();
    assert!(refused.downcast_ref::<CoreError>().is_some(), "{refused:#}");
    assert!(refused.to_string().contains("BFI_BACKEND=garbage"), "{refused:#}");
    std::env::set_var("BFI_BACKEND", "cpu");
    assert!(load().downcast_ref::<CoreError>().is_none(), "the backend is there, the model is not");
}
