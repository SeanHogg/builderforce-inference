//! The shared golden manifest list (`@builderforce/model-artifact`'s
//! `test-fixtures/manifest-golden.json`), read here as BuilderForce's
//! `tenantManifest.golden.test.ts` reads it: every valid path and manifest is accepted, and
//! every invalid one refused, by bfi exactly as by the TypeScript host; and every digest
//! vector is computed as the fixture states. One list, so the two readers of one
//! `manifest.json` cannot drift.
//!
//! Where the fixture is: `BF_MANIFEST_GOLDEN` when set (bfi's CI sparse-checks-out
//! Builderforce.ai and sets it), else the sibling Builderforce.ai checkout under the shared
//! parent directory. A missing fixture FAILS when `BF_MANIFEST_GOLDEN` is set or the `CI`
//! env var is (every CI runner sets it, so a CI job that forgot the checkout cannot pass by
//! skipping); only a local checkout of this repo alone skips, with a line saying so.
//!
//! A fixture read but without the `fileSets` list FAILS when a caller names it with
//! `BF_MANIFEST_GOLDEN` outside CI. On CI the workflow names it, at a ref that may predate the
//! list (`.github/golden-ref` for a release), so there it only says so ([`file_sets_required`]).

use std::ffi::OsString;
use std::path::PathBuf;

use bfi_runtime::digest::{digest_reader, DigestAlg};
use bfi_runtime::manifest::{ArtifactFile, ArtifactManifest};
use serde_json::Value;

/// The env var naming the fixture's absolute path (set by cli-release.yml's test job).
const GOLDEN_ENV: &str = "BF_MANIFEST_GOLDEN";

/// `<parent>/Builderforce.ai/packages/model-artifact/test-fixtures/manifest-golden.json`,
/// where `<parent>` holds both checkouts (this crate is `<parent>/builderforce-inference/crates/bfi-runtime`).
fn sibling_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("Builderforce.ai/packages/model-artifact/test-fixtures/manifest-golden.json")
}

/// The env var every CI runner sets (GitHub Actions sets `CI=true`).
const CI_ENV: &str = "CI";

/// The fixture's path, and whether it is required, from the values of [`GOLDEN_ENV`] and
/// [`CI_ENV`] (an empty value counts as unset): named by [`GOLDEN_ENV`] it is required;
/// else it is the sibling checkout's, required only on CI.
fn fixture_path_from(golden: Option<OsString>, ci: Option<OsString>) -> (PathBuf, bool) {
    let on_ci = ci.is_some_and(|v| !v.is_empty());
    match golden.filter(|v| !v.is_empty()) {
        Some(path) => (PathBuf::from(path), true),
        None => (sibling_path(), on_ci),
    }
}

fn fixture_path() -> (PathBuf, bool) {
    fixture_path_from(std::env::var_os(GOLDEN_ENV), std::env::var_os(CI_ENV))
}

/// Whether a fixture without `fileSets` fails, from the values of [`GOLDEN_ENV`] and [`CI_ENV`]:
/// only when a caller named the fixture itself, not a CI workflow (see the header).
fn file_sets_required(golden: Option<OsString>, ci: Option<OsString>) -> bool {
    let set = |v: Option<OsString>| v.is_some_and(|v| !v.is_empty());
    set(golden) && !set(ci)
}

/// The fixture; `None` (with a skip line) only when it is optional and absent.
fn golden() -> Option<Value> {
    let (path, required) = fixture_path();
    match std::fs::read(&path) {
        Ok(bytes) => Some(serde_json::from_slice(&bytes).expect("manifest-golden.json is JSON")),
        Err(e) if required => panic!(
            "the shared golden manifest fixture is required here ({GOLDEN_ENV} or {CI_ENV} is set) but {} is not readable: {e}",
            path.display()
        ),
        Err(e) => {
            eprintln!("skip: shared golden manifest fixture not found at {} ({e}); the Builderforce.ai checkout is not beside this one and {GOLDEN_ENV} is unset", path.display());
            None
        }
    }
}

fn strings(v: &Value) -> Vec<&str> {
    v.as_array().expect("an array").iter().map(|s| s.as_str().expect("a string")).collect()
}

fn file(path: &str) -> ArtifactFile {
    ArtifactFile { path: path.into(), sha256: "a".repeat(64), bytes: 1, digest_alg: None }
}

/// A case's folder and the manifest's bytes.
fn case(c: &Value) -> (&str, Vec<u8>) {
    let folder = c["folder"].as_str().expect("a folder");
    (folder, serde_json::to_vec(&c["manifest"]).unwrap())
}

/// A text case's folder and the sidecar's raw bytes: its `json` text as UTF-8 (exactly as
/// written: a number token, an escape, a nesting depth reach the reader unchanged, never
/// re-spelled by serde), or its `bytes`.
fn text_case(c: &Value) -> (&str, Vec<u8>) {
    let folder = c["folder"].as_str().expect("a folder");
    if let Some(text) = c["json"].as_str() {
        return (folder, text.as_bytes().to_vec());
    }
    let bytes = c["bytes"].as_array().expect("json or bytes");
    (folder, bytes.iter().map(|b| u8::try_from(b.as_u64().expect("a byte")).expect("a byte value")).collect())
}

/// The fixture's `manifests.<key>` text cases. A fixture from before they existed (a release
/// pinned to an older Builderforce.ai commit, `.github/golden-ref`) has none: that spec holds
/// none, and the line says so. Present, the list is never empty.
fn text_cases<'a>(g: &'a Value, key: &str) -> &'a [Value] {
    match g["manifests"].get(key) {
        None => {
            eprintln!("the golden fixture at this ref has no manifests.{key} cases");
            &[]
        }
        Some(cases) => {
            let cases = cases.as_array().unwrap_or_else(|| panic!("manifests.{key} is a list"));
            assert!(!cases.is_empty(), "manifests.{key} is empty");
            cases
        }
    }
}

/// A digest vector's input: `{ "utf8": text }` or `{ "byte": b, "length": n }`.
fn vector_input(input: &Value) -> Vec<u8> {
    if let Some(text) = input["utf8"].as_str() {
        return text.as_bytes().to_vec();
    }
    let byte = u8::try_from(input["byte"].as_u64().expect("a byte")).expect("a byte value");
    let length = usize::try_from(input["length"].as_u64().expect("a length")).unwrap();
    vec![byte; length]
}

#[test]
fn every_golden_path_is_judged_as_typescript_judges_it() {
    let Some(g) = golden() else { return };
    for p in strings(&g["paths"]["valid"]) {
        assert!(file(p).relative_path().is_ok(), "valid path {p:?} refused: {:?}", file(p).relative_path());
    }
    for p in strings(&g["paths"]["invalid"]) {
        assert!(file(p).relative_path().is_err(), "invalid path {p:?} accepted");
    }
}

#[test]
fn every_golden_manifest_is_judged_as_typescript_judges_it() {
    let Some(g) = golden() else { return };
    let valid = g["manifests"]["valid"].as_array().expect("valid manifests");
    assert!(!valid.is_empty());
    for c in valid {
        let (folder, bytes) = case(c);
        let note = c["note"].as_str().unwrap_or("");
        let m = ArtifactManifest::from_json_in(folder, &bytes).unwrap_or_else(|e| panic!("valid manifest in {folder} ({note}) refused: {e}"));
        for (f, raw) in m.files.iter().zip(c["manifest"]["files"].as_array().unwrap()) {
            match raw.get("digestAlg").and_then(Value::as_str) {
                // An absent digestAlg means plain sha256.
                None => assert_eq!(f.alg(), DigestAlg::Sha256, "{folder}"),
                // Each, known or not, is kept as the manifest spelled it.
                Some(id) => assert_eq!(f.alg(), DigestAlg::from_id(id), "{folder}"),
            }
        }
        if c["manifest"].get("traceId").is_some_and(Value::is_null) {
            assert_eq!(m.trace_id, None, "a null traceId reads as absent");
        }
    }
    let invalid = g["manifests"]["invalid"].as_array().expect("invalid manifests");
    assert!(!invalid.is_empty());
    for c in invalid {
        let (folder, bytes) = case(c);
        let why = c["reason"].as_str().unwrap_or("?");
        assert!(ArtifactManifest::from_json_in(folder, &bytes).is_err(), "invalid manifest ({why}) in {folder:?} accepted");
    }
}

#[test]
fn regression_every_golden_sidecar_text_is_judged_as_typescript_judges_it() {
    // regression: the readers disagreed on text the parsed cases cannot carry (a lone
    // surrogate escape, invalid UTF-8, a BOM, nesting past 127, 1e400, excess digits).
    let Some(g) = golden() else { return };
    for c in text_cases(&g, "validText") {
        let (folder, bytes) = text_case(c);
        let note = c["note"].as_str().unwrap_or("");
        ArtifactManifest::from_json_in(folder, &bytes).unwrap_or_else(|e| panic!("valid sidecar text in {folder} ({note}) refused: {e}"));
    }
    for c in text_cases(&g, "invalidText") {
        let (folder, bytes) = text_case(c);
        let why = c["reason"].as_str().unwrap_or("?");
        assert!(ArtifactManifest::from_json_in(folder, &bytes).is_err(), "invalid sidecar text ({why}) in {folder:?} accepted");
    }
}

#[test]
fn regression_every_golden_adapter_opens_the_files_typescript_opens() {
    // regression: bfi served only a file named adapter_model.safetensors, and refused a root
    // one beside a checkpoint's. A fixture from before the cases existed has none.
    let Some(g) = golden() else { return };
    let Some(cases) = g.get("adapterWeights") else {
        eprintln!("the golden fixture at this ref has no adapterWeights cases");
        return;
    };
    let cases = cases.as_array().expect("adapterWeights is a list");
    assert!(!cases.is_empty(), "adapterWeights is empty");
    for c in cases {
        let note = c["note"].as_str().unwrap_or("");
        let files: Vec<Value> = strings(&c["files"]).into_iter().map(|p| serde_json::to_value(file(p)).unwrap()).collect();
        let manifest = serde_json::json!({
            "id": "lora1", "tenantId": 1, "format": "lora-adapter", "architecture": "qwen3",
            "license": "apache-2.0", "adapterOf": "base1", "files": files
        });
        let m = ArtifactManifest::from_json_in("lora1", manifest.to_string().as_bytes()).unwrap_or_else(|e| panic!("{note}: {e}"));
        let opened = m.adapter_files().ok().map(|f| serde_json::json!({ "weights": f.weights.path, "config": f.config.path }));
        assert_eq!(opened.unwrap_or(Value::Null), c["serves"], "{note}");
    }
}

#[test]
fn regression_every_golden_file_set_is_judged_as_typescript_judges_it() {
    // regression: a file that is also another file's folder (a.json, a.json/config.json) was
    // accepted. A fixture from before the cases existed has none.
    let Some(g) = golden() else { return };
    let Some(sets) = g.get("fileSets") else {
        let required = file_sets_required(std::env::var_os(GOLDEN_ENV), std::env::var_os(CI_ENV));
        assert!(!required, "{GOLDEN_ENV} names a golden fixture without the fileSets cases: {}", fixture_path().0.display());
        eprintln!("the golden fixture at this ref has no fileSets cases");
        return;
    };
    let read = |c: &Value| {
        let files: Vec<ArtifactFile> = strings(&c["files"]).into_iter().map(file).collect();
        let manifest = serde_json::json!({
            "id": "base1", "tenantId": 1, "format": "gguf", "architecture": "qwen3",
            "license": "apache-2.0", "provenance": {}, "files": files
        });
        ArtifactManifest::from_json_in("base1", manifest.to_string().as_bytes()).map(|_| ())
    };
    let (valid, conflicting) = (sets["valid"].as_array().expect("valid sets"), sets["conflicting"].as_array().expect("conflicting sets"));
    assert!(!valid.is_empty() && !conflicting.is_empty());
    for c in valid {
        assert_eq!(read(c), Ok(()), "{}", c["note"]);
    }
    for c in conflicting {
        let pair = strings(&c["conflict"]);
        let reason = read(c).expect_err(c["note"].as_str().unwrap_or("?"));
        assert!(reason.contains(&format!("duplicate file: {:?} and {:?} ", pair[0], pair[1])), "{}: {reason}", c["note"]);
    }
}

#[test]
fn every_golden_digest_vector_is_computed_as_stated() {
    let Some(g) = golden() else { return };
    let vectors = g["digestVectors"].as_array().expect("digestVectors");
    assert!(!vectors.is_empty());
    for v in vectors {
        let alg = DigestAlg::from_id(v["alg"].as_str().expect("an alg"));
        let input = vector_input(&v["input"]);
        let (got, len) = digest_reader(input.as_slice(), &alg).unwrap_or_else(|e| panic!("{alg:?}: {e}"));
        assert_eq!(len, input.len() as u64);
        assert_eq!(got, v["expected"].as_str().expect("an expected digest"), "{alg:?} over {}", v["input"]);
    }
}

#[test]
fn regression_a_missing_fixture_fails_on_ci_even_without_the_env_var() {
    let some = |s: &str| Some(OsString::from(s));
    // regression: on CI without BF_MANIFEST_GOLDEN the missing fixture skipped, invisibly.
    assert_eq!(fixture_path_from(None, some("true")), (sibling_path(), true));
    assert_eq!(fixture_path_from(some(""), some("1")), (sibling_path(), true), "an empty path is unset");
    assert_eq!(fixture_path_from(some("/x/golden.json"), None), (PathBuf::from("/x/golden.json"), true));
    assert_eq!(fixture_path_from(None, None), (sibling_path(), false), "a local checkout alone skips");
    assert_eq!(fixture_path_from(None, some("")), (sibling_path(), false));
}

#[test]
fn regression_a_named_fixture_without_file_sets_fails_outside_ci() {
    let some = |s: &str| Some(OsString::from(s));
    // regression: a caller's own fixture without the list passed, having checked nothing.
    assert!(file_sets_required(some("/x/golden.json"), None));
    assert!(file_sets_required(some("/x/golden.json"), some("")));
    assert!(!file_sets_required(some("/x/golden.json"), some("true")), "a release's pinned ref may predate the list");
    assert!(!file_sets_required(None, None));
    assert!(!file_sets_required(some(""), None), "an empty path is unset");
}

#[test]
fn the_sibling_fixture_path_reaches_the_other_checkout() {
    // The parent of the three `..` is the directory holding both repos.
    let parts: Vec<String> = sibling_path().components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    assert!(parts.ends_with(&["Builderforce.ai", "packages", "model-artifact", "test-fixtures", "manifest-golden.json"].map(String::from)));
}
