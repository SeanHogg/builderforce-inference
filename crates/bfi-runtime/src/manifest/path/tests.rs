//! The artifact-path rules (moved with `manifest/path.rs` from `manifest/tests.rs` and
//! `manifest/tests/parity.rs`, unchanged but for the canonical spelling noted below).

use std::path::PathBuf;

use serde_json::json;

use super::*;
use crate::manifest::tests::adapter_manifest;
use crate::manifest::ArtifactManifest;

fn file(path: &str) -> ArtifactFile {
    ArtifactFile { path: path.into(), sha256: "a".repeat(64), bytes: 1, digest_alg: None }
}

#[test]
fn regression_a_file_path_outside_the_artifact_directory_refuses_the_manifest() {
    let file = |path: &str| ArtifactFile { path: path.into(), sha256: "aa".into(), bytes: 1, digest_alg: None };
    assert_eq!(file("sub/model.gguf").relative_path(), Ok(["sub", "model.gguf"].iter().collect::<PathBuf>()));
    // regression: a `.` segment is refused (as BuilderForce's isSafeArtifactPath does), no
    // longer normalised away.
    assert!(file("./model.gguf").relative_path().is_err());
    for bad in ["../x.gguf", "sub/../../x.gguf", "..\\x.gguf", "/etc/x.gguf", "\\\\server\\x.gguf", "C:\\x.gguf", "c:x.gguf", "", ".", "a.gguf:ads"] {
        let reason = file(bad).relative_path().unwrap_err();
        assert!(reason.starts_with(MANIFEST_FILE), "{bad:?}: {reason}");
    }
    let mut m = adapter_manifest();
    m["files"][0]["path"] = json!("../x.gguf");
    let reason = ArtifactManifest::from_json(m.to_string().as_bytes()).unwrap_err();
    assert!(reason.contains("leaves the artifact directory"), "{reason}");
}

#[test]
fn regression_a_path_typescript_refuses_is_refused_not_normalised() {
    let file = |path: &str| ArtifactFile { path: path.into(), sha256: "aa".into(), bytes: 1, digest_alg: None };
    // Each was accepted (normalised) before; BuilderForce refuses each.
    for (bad, why) in [
        ("a/./b.gguf", "segment"),
        ("a//b.gguf", "segment"),
        ("a/ /b.gguf", "segment"),
        ("a/b.gguf/", "segment"),
        ("a\\b.gguf", "backslash"),
    ] {
        let reason = file(bad).relative_path().unwrap_err();
        assert!(reason.contains(why), "{bad:?}: {reason}");
    }
    assert_eq!(file("a/b/c.bin").relative_path(), Ok(["a", "b", "c.bin"].iter().collect::<PathBuf>()));
}

#[test]
fn is_blank_is_rust_or_js_whitespace() {
    for blank in ["", " ", "\t\n", "\u{85}", "\u{FEFF}", "\u{A0}\u{2028}", " \u{FEFF} "] {
        assert!(is_blank(blank), "{blank:?}");
    }
    for not in ["a", " a ", "\u{200B}"] {
        assert!(!is_blank(not), "{not:?}");
    }
}

#[test]
fn regression_a_control_char_or_a_unicode_blank_segment_refuses_the_path() {
    for (bad, why) in [
        ("a\u{0}b.gguf", "control"),
        ("a\u{1}b.gguf", "control"),
        ("a\u{1F}b.gguf", "control"),
        ("a\u{7F}b.gguf", "control"),
        ("a/\u{85}/b.gguf", "segment"),
        ("a/\u{FEFF}/b.gguf", "segment"),
        ("\u{FEFF}", "empty"),
    ] {
        let reason = file(bad).relative_path().unwrap_err();
        assert!(reason.contains(why), "{bad:?}: {reason}");
    }
    assert!(file("a/\u{200B}b.gguf").relative_path().is_ok(), "a zero-width space is not whitespace to either reader");
}

#[test]
fn regression_a_path_longer_than_512_utf16_units_is_refused() {
    // regression: bfi had no length limit; TypeScript refuses `path.length > 512`.
    assert!(file(&"a".repeat(512)).relative_path().is_ok());
    let reason = file(&"a".repeat(513)).relative_path().unwrap_err();
    assert!(reason.contains("longer than 512 UTF-16 units"), "{reason}");
    // Counted as JS counts `length` (UTF-16 units), never UTF-8 bytes or chars.
    assert!(file(&"€".repeat(512)).relative_path().is_ok(), "1536 UTF-8 bytes, 512 units");
    assert!(file(&"😀".repeat(257)).relative_path().is_err(), "257 chars, 514 units");
}

#[test]
fn path_in_joins_a_file_inside_the_artifact() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("sub")).unwrap();
    std::fs::write(dir.path().join("sub").join("m.gguf"), b"GGUF").unwrap();
    let file = |path: &str| ArtifactFile { path: path.into(), sha256: String::new(), bytes: 1, digest_alg: None };
    // regression: an existing file is its canonical path (what is opened is what was checked),
    // spelled without Windows' `\\?\` prefix (L-d: `bf_home::canonicalize`).
    let real = bf_home::canonicalize(&dir.path().join("sub").join("m.gguf")).unwrap();
    assert!(!real.to_string_lossy().starts_with(r"\\?\"), "{}", real.display());
    assert_eq!(file("sub/m.gguf").path_in(dir.path()), Ok(real));
    assert_eq!(file("missing.gguf").path_in(dir.path()), Ok(dir.path().join("missing.gguf")), "the caller reports it missing");
}

#[cfg(unix)]
#[test]
fn regression_a_symlink_out_of_the_artifact_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let outside = root.path().join("outside.gguf");
    std::fs::write(&outside, b"GGUF").unwrap();
    let dir = root.path().join("art");
    std::fs::create_dir_all(&dir).unwrap();
    std::os::unix::fs::symlink(&outside, dir.join("m.gguf")).unwrap();
    let file = ArtifactFile { path: "m.gguf".into(), sha256: String::new(), bytes: 4, digest_alg: None };
    let reason = file.path_in(&dir).unwrap_err();
    assert!(reason.contains("resolves outside the artifact directory"), "{reason}");
}

#[cfg(unix)]
#[test]
fn regression_a_symlinked_artifact_directory_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let real = root.path().join("real");
    std::fs::create_dir_all(&real).unwrap();
    std::fs::write(real.join("m.gguf"), b"GGUF").unwrap();
    let dir = root.path().join("art");
    std::os::unix::fs::symlink(&real, &dir).unwrap();
    // regression: the file resolved inside the symlink's target, so it was accepted.
    let reason = file("m.gguf").path_in(&dir).unwrap_err();
    assert!(reason.contains("is a symlink"), "{reason}");
}

#[test]
fn regression_a_file_whose_size_on_disk_differs_from_the_manifest_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    std::fs::write(&path, b"GGUF").unwrap();
    let mut f = file("m.gguf");
    f.bytes = 4;
    assert_eq!(f.size_on_disk(&path), Ok(4));
    f.bytes = 5;
    assert_eq!(f.size_on_disk(&path), Err("m.gguf: 4 bytes on disk, the manifest says 5".into()));
    assert!(f.size_on_disk(&dir.path().join("gone.gguf")).unwrap_err().starts_with("m.gguf: "));
}
