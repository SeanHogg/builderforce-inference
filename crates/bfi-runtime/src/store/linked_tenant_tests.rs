//! A store whose `tenant` root is itself a link: the artifacts moved to another drive. On
//! Windows the link is a junction, which needs no administrator rights.

#[cfg(unix)]
use std::os::unix::fs::symlink;

use super::*;

const SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

/// Install the GGUF artifact `id` in the folder `tenant`.
fn install(tenant: &Path, id: &str) {
    let dir = tenant.join(id);
    std::fs::create_dir_all(&dir).unwrap();
    let manifest = format!(
        r#"{{"id":"{id}","tenantId":1,"format":"gguf","architecture":"qwen3","license":"mit",
            "files":[{{"path":"model.gguf","sha256":"{SHA}","bytes":4}}]}}"#
    );
    std::fs::write(dir.join(MANIFEST_FILE), manifest).unwrap();
    std::fs::write(dir.join("model.gguf"), b"GGUF").unwrap();
}

/// Makes `link` lead to the folder `to`; false where that cannot be done, which skips the test
/// by name. On CI (every runner sets `CI`) it fails instead.
#[cfg(unix)]
fn link_folder(to: &Path, link: &Path) -> bool {
    symlink(to, link).unwrap();
    true
}

#[cfg(windows)]
fn link_folder(to: &Path, link: &Path) -> bool {
    let made = std::process::Command::new("cmd").args(["/C", "mklink", "/J"]).arg(link).arg(to).output();
    let why = match made {
        Ok(made) if made.status.success() => return true,
        Ok(made) => format!("{}: {}", made.status, String::from_utf8_lossy(&made.stderr).trim()),
        Err(e) => e.to_string(),
    };
    assert!(std::env::var_os("CI").is_none(), "mklink /J made no junction: {why}");
    bfi_core::skip_test(&format!("mklink /J made no junction: {why}"));
    false
}

/// A store, and the folder outside it that its `tenant` links to, holding the artifact `a1`.
fn moved() -> Option<(tempfile::TempDir, tempfile::TempDir)> {
    let (store, elsewhere) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    install(elsewhere.path(), "a1");
    link_folder(elsewhere.path(), &store.path().join(TENANT_DIR)).then_some((store, elsewhere))
}

fn names(scan: &StoreScan) -> Vec<&str> {
    scan.models.iter().map(|m| m.name.as_str()).collect()
}

fn refusals(scan: &StoreScan) -> Vec<(&Path, &str)> {
    scan.refused.iter().map(|r| (r.path.as_path(), r.reason.as_str())).collect()
}

#[test]
fn regression_a_linked_tenant_root_serves_its_artifacts_and_is_not_refused() {
    // regression: the link was reported as a symlinked folder while its artifacts were served.
    let Some((store, elsewhere)) = moved() else { return };
    let s = store.path();
    let scan = scan_store(s).unwrap();
    assert_eq!((names(&scan), refusals(&scan)), (vec!["tenant/a1"], vec![]));
    let hit = scan.resolve_in_store(s, "tenant/a1").unwrap();
    assert_eq!(hit.path, bf_home::canonicalize(&elsewhere.path().join("a1").join("model.gguf")).unwrap());
    assert_eq!(scan.artifact_dir("tenant/a1"), Some(s.join(TENANT_DIR).join("a1").as_path()), "removed through the store");
}

#[test]
fn regression_a_linked_artifact_folder_below_a_linked_root_is_refused() {
    let Some((store, elsewhere)) = moved() else { return };
    let outside = tempfile::tempdir().unwrap();
    install(outside.path(), "a2");
    assert!(link_folder(&outside.path().join("a2"), &elsewhere.path().join("a2")), "the root's link was made");
    let scan = scan_store(store.path()).unwrap();
    assert_eq!(names(&scan), ["tenant/a1"]);
    let refusal = scan.refusal_of("tenant/a2").expect("refused");
    assert!(refusal.reason.contains("is a symlink"), "{}", refusal.reason);
}

/// Unix only: Windows gives a link to a file to administrators alone.
#[cfg(unix)]
#[test]
fn regression_no_plain_name_reaches_a_tenant_file_through_a_linked_root() {
    // regression: the file resolves outside the store, so a link to it passed for an import's.
    let (store, _elsewhere) = moved().unwrap();
    let s = store.path();
    symlink(s.join(TENANT_DIR).join("a1").join("model.gguf"), s.join("sneak.gguf")).unwrap();
    let scan = scan_store(s).unwrap();
    assert_eq!(names(&scan), ["tenant/a1"], "the link is not listed");
    assert_eq!(scan.refused.len(), 1, "{:?}", scan.refused);
    assert!(scan.refused[0].reason.contains("into the store's tenant/ folder"), "{:?}", scan.refused);
    for name in ["tenant/a1/model.gguf", "Tenant/a1/model.gguf", "sneak.gguf", "sneak", "model"] {
        assert!(matches!(scan.resolve_in_store(s, name), Err(Unresolved::NotFound(_))), "{name}");
    }
}

#[test]
fn regression_a_tenant_root_linked_to_a_folder_of_the_store_is_not_listed_twice() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    install(&s.join("data").join("artifacts"), "a1");
    std::fs::write(s.join("data").join("Q4.gguf"), b"GGUF").unwrap();
    if !link_folder(&s.join("data").join("artifacts"), &s.join(TENANT_DIR)) {
        return;
    }
    let scan = scan_store(s).unwrap();
    assert_eq!((names(&scan), refusals(&scan)), (vec!["Q4", "tenant/a1"], vec![]));
    assert!(scan.resolve_in_store(s, "data/artifacts/a1/model.gguf").is_err(), "only by its tenant name");
    assert!(scan.resolve_in_store(s, "data/Q4.gguf").is_ok());
}

/// Linux only: there `Tenant` is an entry of its own beside `tenant`.
#[cfg(target_os = "linux")]
#[test]
fn regression_a_link_with_a_reserved_name_that_is_not_the_stores_own_is_refused() {
    let (store, elsewhere) = moved().unwrap();
    let s = store.path();
    let other = tempfile::tempdir().unwrap();
    // One to another folder, one to the very folder `tenant` leads to.
    symlink(other.path(), s.join("Tenant")).unwrap();
    symlink(elsewhere.path(), s.join("TENANT")).unwrap();
    let scan = scan_store(s).unwrap();
    assert_eq!(names(&scan), ["tenant/a1"]);
    let mut refused = refusals(&scan);
    refused.sort();
    assert_eq!(refused, [(s.join("TENANT").as_path(), walk::RESERVED_FOLDER), (s.join("Tenant").as_path(), walk::RESERVED_FOLDER)]);
}
