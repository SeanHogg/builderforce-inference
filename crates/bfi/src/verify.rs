//! `bfi verify <model>`: a stored tenant artifact checked against its `manifest.json`, file
//! by file (size, then digest under its `digestAlg`, `bfi_runtime::digest`).
//!
//! bfi never downloads tenant artifacts (the editor host writes them into the store), so
//! this is where a CLI or Synapse user validates one end to end. It is the only place bfi
//! hashes a tenant artifact: `bfi ls`, `bfi run` and `bfi serve` rely on the store scan,
//! which serves only files the manifest lists, inside the artifact directory, at the size the
//! manifest says (`ArtifactFile::size_on_disk`), and never re-hashes gigabytes.

use std::fs;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use bfi_runtime::digest::verify_artifact;
use bfi_runtime::manifest::{tenant_model_name, ArtifactManifest, MANIFEST_FILE};
use bfi_runtime::{models_dir, scan_store};

/// One manifest file's result: its manifest path, and why it failed (`Err`).
pub type FileCheck = (String, Result<(), String>);

/// `bfi verify`: print one line per file; an error when any file fails.
pub fn run(model: &str) -> Result<()> {
    let checks = verify_in_store(&models_dir(), model)?;
    let failed = checks.iter().filter(|(_, r)| r.is_err()).count();
    for (path, result) in &checks {
        match result {
            Ok(()) => println!("ok    {path}"),
            Err(reason) => println!("FAIL  {reason}"),
        }
    }
    if failed > 0 {
        bail!("{model}: {failed} of {} files failed verification", checks.len());
    }
    println!("{model}: {} files verified", checks.len());
    Ok(())
}

/// Verify the tenant artifact `model` (`tenant/<artifactId>`, or the bare artifact id) in
/// the store at `store`, served or refused (an adapter whose base is missing is verified
/// too). An artifact whose manifest could not be read is an error with the store's reason
/// (found by its directory name), and one whose manifest lists no files is an error, never
/// a silent pass.
pub fn verify_in_store(store: &Path, model: &str) -> Result<Vec<FileCheck>> {
    let scan = scan_store(store)?;
    let qualified = tenant_model_name(model);
    let name = if scan.artifact_dir(model).is_some() { model } else { qualified.as_str() };
    if let Some(refusal) = scan.refusal_of(name).filter(|r| r.model.is_none()) {
        bail!("{model}: {} ({})", refusal.reason, refusal.path.display());
    }
    let dir = scan
        .artifact_dir(name)
        .ok_or_else(|| anyhow!("no tenant artifact named {model} in {} (bfi ls lists them)", store.display()))?;
    let path = dir.join(MANIFEST_FILE);
    let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    // The store scan's own check (`from_json_in`): a manifest that lists no files is refused,
    // never a silent pass.
    let folder = dir
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow!("{model}: folder name {:?} is not UTF-8 ({})", dir.file_name(), dir.display()))?;
    let manifest = ArtifactManifest::from_json_in(folder, &bytes).map_err(|reason| anyhow!("{model}: {reason} ({})", dir.display()))?;
    Ok(verify_artifact(dir, &manifest))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A well-formed digest no file here has.
    const WRONG_SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";

    fn write(path: &Path, bytes: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    fn sha(bytes: &[u8], alg: bfi_runtime::digest::DigestAlg) -> String {
        bfi_runtime::digest::digest_reader(bytes, &alg).unwrap().0
    }

    /// A tenant gguf artifact `id` whose `model.gguf` holds `GGUF`, listed with `sha256`/`alg`.
    fn artifact(store: &Path, id: &str, sha256: &str, alg: Option<&str>) {
        let dir = store.join("tenant").join(id);
        let alg = alg.map(|a| format!(r#","digestAlg":"{a}""#)).unwrap_or_default();
        let manifest = format!(
            r#"{{"id":"{id}","tenantId":1,"format":"gguf","architecture":"qwen3","license":"mit","files":[{{"path":"model.gguf","sha256":"{sha256}","bytes":4{alg}}}]}}"#
        );
        write(&dir.join(MANIFEST_FILE), manifest.as_bytes());
        write(&dir.join("model.gguf"), b"GGUF");
    }

    #[test]
    fn a_stored_artifact_verifies_under_either_digest_algorithm() {
        use bfi_runtime::digest::DigestAlg;
        let store = tempfile::tempdir().unwrap();
        artifact(store.path(), "plain", &sha(b"GGUF", DigestAlg::Sha256), None);
        artifact(store.path(), "parts", &sha(b"GGUF", DigestAlg::Sha256Parts32MiB), Some("sha256-parts-32MiB"));
        for name in ["tenant/plain", "plain", "tenant/parts"] {
            let checks = verify_in_store(store.path(), name).unwrap();
            assert_eq!(checks, vec![("model.gguf".to_string(), Ok(()))], "{name}");
        }
    }

    #[test]
    fn regression_a_tampered_file_fails_verification_with_the_reason() {
        let store = tempfile::tempdir().unwrap();
        artifact(store.path(), "bad", WRONG_SHA, None);
        let checks = verify_in_store(store.path(), "tenant/bad").unwrap();
        let reason = checks[0].1.as_ref().unwrap_err();
        assert!(reason.starts_with("model.gguf: sha256 ") && reason.contains("does not match"), "{reason}");
    }

    #[test]
    fn a_refused_adapter_is_still_verified_and_an_unknown_name_is_an_error() {
        let store = tempfile::tempdir().unwrap();
        let dir = store.path().join("tenant").join("l1");
        let weights = b"weights";
        let sha = sha(weights, bfi_runtime::digest::DigestAlg::Sha256);
        let manifest = format!(
            r#"{{"id":"l1","tenantId":1,"format":"lora-adapter","architecture":"qwen3","license":"mit","adapterOf":"missing","files":[{{"path":"adapter_model.safetensors","sha256":"{sha}","bytes":7}}]}}"#
        );
        write(&dir.join(MANIFEST_FILE), manifest.as_bytes());
        write(&dir.join("adapter_config.json"), br#"{"r":8}"#);
        write(&dir.join("adapter_model.safetensors"), weights);
        let checks = verify_in_store(store.path(), "tenant/l1").unwrap();
        assert_eq!(checks, vec![("adapter_model.safetensors".to_string(), Ok(()))], "its base being missing does not stop verify");
        assert!(verify_in_store(store.path(), "tenant/ghost").unwrap_err().to_string().contains("no tenant artifact named"));
    }

    #[test]
    fn regression_an_unreadable_manifest_reports_its_reason_not_no_such_artifact() {
        let store = tempfile::tempdir().unwrap();
        write(&store.path().join("tenant").join("broken").join(MANIFEST_FILE), b"{not json");
        for name in ["tenant/broken", "broken"] {
            let err = verify_in_store(store.path(), name).unwrap_err().to_string();
            assert!(err.starts_with(&format!("{name}: {MANIFEST_FILE}: ")), "{err}");
            assert!(!err.contains("no tenant artifact named"), "{err}");
        }
    }

    #[test]
    fn regression_an_unknown_digest_alg_fails_only_that_file_in_verify() {
        use bfi_runtime::digest::DigestAlg;
        let store = tempfile::tempdir().unwrap();
        artifact(store.path(), "future", &sha(b"GGUF", DigestAlg::Sha256), Some("blake3"));
        // Still listed and served...
        let scan = scan_store(store.path()).unwrap();
        assert!(scan.models.iter().any(|m| m.name == "tenant/future"), "{:?}", scan.refused);
        // ...and only verify fails it.
        let checks = verify_in_store(store.path(), "tenant/future").unwrap();
        assert_eq!(checks, vec![("model.gguf".to_string(), Err("model.gguf: unsupported digestAlg blake3".to_string()))]);
    }

    #[test]
    fn a_manifest_that_lists_no_files_is_an_error_not_a_pass() {
        let store = tempfile::tempdir().unwrap();
        let dir = store.path().join("tenant").join("empty");
        write(&dir.join(MANIFEST_FILE), br#"{"id":"empty","tenantId":1,"format":"gguf","architecture":"qwen3","license":"mit"}"#);
        write(&dir.join("model.gguf"), b"GGUF");
        let err = verify_in_store(store.path(), "tenant/empty").unwrap_err().to_string();
        assert!(err.contains("lists no files"), "{err}");
    }
}
