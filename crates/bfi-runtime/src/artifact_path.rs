//! Which artifact paths are refused, held to BuilderForce's `isSafeArtifactPath`
//! (`@builderforce/model-artifact`'s `artifactPath.ts`; the shared golden fixture is the
//! spec). Text rules only, no file is touched, so every target compiles them: the browser
//! engine too, whose build has no `manifest` module. Tested through `manifest/path/tests.rs`.

use std::path::{Component, PathBuf};

/// The sidecar's file name in an artifact directory.
pub const MANIFEST_FILE: &str = "manifest.json";

/// The longest artifact file path, in UTF-16 code units (`MAX_ARTIFACT_PATH_LENGTH` in
/// `artifactPath.ts`, which measures a JS string's `length`): the API's R2-key bound.
pub const MAX_ARTIFACT_PATH_LENGTH: usize = 512;

/// `path` held to the rules of a manifest's `files[].path`, or why it breaks one: THE one
/// check of a path that must stay inside a folder.
pub(crate) fn safe_path(path: &str) -> Result<PathBuf, String> {
    let refuse = |why: &str| Err(why.to_string());
    if is_blank(path) {
        return refuse("is empty");
    }
    if path.encode_utf16().count() > MAX_ARTIFACT_PATH_LENGTH {
        return refuse(&format!("is longer than {MAX_ARTIFACT_PATH_LENGTH} UTF-16 units"));
    }
    if path.chars().any(is_control) {
        return refuse("has a control character (U+0000-U+001F or U+007F)");
    }
    if path.starts_with('/') || path.contains(':') {
        return refuse("is absolute (a root, drive or stream)");
    }
    let segments: Vec<&str> = path.split('/').collect();
    if drop_trailing(segments[0]).eq_ignore_ascii_case(MANIFEST_FILE) {
        return refuse("conflicts with the artifact completion marker");
    }
    if segments.contains(&"..") {
        return refuse("leaves the artifact directory");
    }
    if path.contains('\\') {
        return refuse("has a backslash (paths are /-separated)");
    }
    if segments.iter().any(|s| is_blank(s) || *s == ".") {
        return refuse("has an empty, blank or `.` segment");
    }
    let relative: PathBuf = segments.iter().collect();
    if !relative.components().all(|c| matches!(c, Component::Normal(_))) {
        return refuse("is not a file inside the artifact directory");
    }
    Ok(relative)
}

/// `segment` without the trailing dots and spaces Windows drops from a file name.
pub(crate) fn drop_trailing(segment: &str) -> &str {
    segment.trim_end_matches(['.', ' '])
}

/// Whether a path (or one of its segments) is blank: empty, or every char whitespace, where
/// whitespace is Rust's `char::is_whitespace` or U+FEFF. That is the union of what JS `\s`
/// and Rust call whitespace, the rule the shared golden fixture states for both readers.
pub fn is_blank(s: &str) -> bool {
    s.chars().all(|c| c.is_whitespace() || c == '\u{FEFF}')
}

/// A C0 control character or DEL (U+0000-U+001F, U+007F): never in an artifact path.
fn is_control(c: char) -> bool {
    matches!(c, '\u{0}'..='\u{1F}' | '\u{7F}')
}
