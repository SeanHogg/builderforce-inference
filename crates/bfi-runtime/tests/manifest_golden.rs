//! The shared golden manifest list (`@builderforce/model-artifact`'s
//! `test-fixtures/manifest-golden.json`), read here as BuilderForce's
//! `tenantManifest.golden.test.ts` reads it: every valid path and manifest is accepted, and
//! every invalid one refused, by bfi exactly as by the TypeScript host; and every digest
//! vector is computed as the fixture states. One list, so the two readers of one
//! `manifest.json` cannot drift.
//!
//! Where the fixture is: `BF_MANIFEST_GOLDEN` when set (bfi's CI sparse-checks-out
//! Builderforce.ai and sets it; a missing file there FAILS), else the sibling
//! Builderforce.ai checkout under the shared parent directory (a missing file there skips,
//! with a line saying so, for a checkout of this repo alone).

use std::path::PathBuf;

use bfi_runtime::digest::{digest_reader, DigestAlg};
use bfi_runtime::manifest::{ArtifactFile, ArtifactManifest};
use serde_json::Value;

/// The env var naming the fixture's absolute path (set by release.yml's test job).
const GOLDEN_ENV: &str = "BF_MANIFEST_GOLDEN";

/// `<parent>/Builderforce.ai/packages/model-artifact/test-fixtures/manifest-golden.json`,
/// where `<parent>` holds both checkouts (this crate is `<parent>/builderforce-inference/crates/bfi-runtime`).
fn sibling_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("Builderforce.ai/packages/model-artifact/test-fixtures/manifest-golden.json")
}

/// The fixture's path, and whether it is required (named by [`GOLDEN_ENV`]).
fn fixture_path() -> (PathBuf, bool) {
    match std::env::var_os(GOLDEN_ENV).filter(|v| !v.is_empty()) {
        Some(path) => (PathBuf::from(path), true),
        None => (sibling_path(), false),
    }
}

/// The fixture; `None` (with a skip line) only when it is optional and absent.
fn golden() -> Option<Value> {
    let (path, required) = fixture_path();
    match std::fs::read(&path) {
        Ok(bytes) => Some(serde_json::from_slice(&bytes).expect("manifest-golden.json is JSON")),
        Err(e) if required => panic!("{GOLDEN_ENV}={} is not readable: {e}", path.display()),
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
fn the_sibling_fixture_path_reaches_the_other_checkout() {
    // The parent of the three `..` is the directory holding both repos.
    let parts: Vec<String> = sibling_path().components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    assert!(parts.ends_with(&["Builderforce.ai", "packages", "model-artifact", "test-fixtures", "manifest-golden.json"].map(String::from)));
}
