//! `~/.builderforce` — the one per-user state directory every Builderforce service keeps
//! its files under (the desktop context service, the bfi server, the model store), the one
//! user-only write its discovery files use, how processes share a file there, and the room
//! its disk has.

mod disk;
mod shared_file;

use std::path::{Path, PathBuf};

pub use disk::free_disk_space;
pub use shared_file::{lock_within, remove_if_there, replace_file};

/// `~/.builderforce` (`./.builderforce` when the OS reports no home directory).
pub fn builderforce_dir() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from(".")).join(".builderforce")
}

/// The path in the environment variable `var` when it is set and not blank (trimmed), else
/// `~/.builderforce/<leaf>` — the rule `@seanhogg/builderforce-local-inference`'s
/// `defaultModelStoreDir` applies to `BFI_MODELS_DIR`, so every host finds one store.
pub fn env_or_home(var: &str, leaf: &str) -> PathBuf {
    override_path(std::env::var(var).ok().as_deref()).unwrap_or_else(|| builderforce_dir().join(leaf))
}

/// An environment override as a path: the value trimmed, `None` when unset or blank.
fn override_path(value: Option<&str>) -> Option<PathBuf> {
    value.map(str::trim).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// `std::fs::canonicalize` without Windows' `\\?\` verbatim prefix, so a canonical path
/// displays, stores and compares as users and clients spell it (`C:\x`, never `\\?\C:\x`).
/// A verbatim UNC path (`\\?\UNC\server\share`) keeps its prefix: stripping it would not
/// name the same place. Elsewhere this is `canonicalize` unchanged.
pub fn canonicalize(path: &Path) -> std::io::Result<PathBuf> {
    std::fs::canonicalize(path).map(without_verbatim_prefix)
}

fn without_verbatim_prefix(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(rest) if !rest.starts_with("UNC\\") => PathBuf::from(rest),
        _ => path,
    }
}

/// Whether `a` and `b` (followed through any symlink) are one file or directory: the same
/// device and inode on Unix, whatever either path's spelling or letter case; elsewhere the
/// same canonical path ([`canonicalize`]; Windows' canonical form carries each name's case
/// as stored, so `Tenant` and `tenant` agree exactly when they are one folder). The ONE
/// same-file rule (the model store walk's tenant-folder check).
pub fn same_file(a: &Path, b: &Path) -> std::io::Result<bool> {
    same_by_identity(a, b, true)
}

/// [`same_file`] of the links themselves: on Unix two links to one folder are two entries.
/// Elsewhere it is exactly [`same_file`] (names differing only by case are one entry there).
pub fn same_link(a: &Path, b: &Path) -> std::io::Result<bool> {
    same_by_identity(a, b, false)
}

#[cfg(unix)]
fn same_by_identity(a: &Path, b: &Path, follow: bool) -> std::io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let stat = |path: &Path| if follow { std::fs::metadata(path) } else { std::fs::symlink_metadata(path) };
    let (a, b) = (stat(a)?, stat(b)?);
    Ok(a.dev() == b.dev() && a.ino() == b.ino())
}

#[cfg(not(unix))]
fn same_by_identity(a: &Path, b: &Path, _follow: bool) -> std::io::Result<bool> {
    Ok(canonicalize(a)? == canonicalize(b)?)
}

/// [`same_file`], or, off Unix, also a HARD LINK of one to the other: there a hard link's
/// canonical path is its own name, so a link and its target are taken as one file when they
/// share size and modification time (one file record holds both). Only for a check that
/// asks "is this link still the blob?" (`bfi import-ollama`'s staleness check): two distinct
/// files of equal size and mtime read as one here. On Unix it is exactly [`same_file`].
pub fn same_file_or_hard_link(a: &Path, b: &Path) -> std::io::Result<bool> {
    if same_file(a, b)? {
        return Ok(true);
    }
    if cfg!(unix) {
        return Ok(false);
    }
    let (a, b) = (std::fs::metadata(a)?, std::fs::metadata(b)?);
    Ok(a.len() == b.len() && a.modified()? == b.modified()?)
}

/// Write `bytes` to `path` (create or truncate) readable by this user only: mode `0600`
/// on Unix. Elsewhere a plain write — the file lives under the user's profile, whose ACL
/// already excludes other users.
#[cfg(unix)]
pub fn write_private(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path)?;
    f.write_all(bytes)?;
    Ok(())
}

/// See the Unix version: a plain write under the user's profile.
#[cfg(not(unix))]
pub fn write_private(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    std::fs::write(path, bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_env_or_home_prefers_the_variable_then_the_builderforce_dir() {
        let var = "BF_HOME_TEST_ENV_OR_HOME";
        std::env::remove_var(var);
        let fallback = env_or_home(var, "leaf.json");
        assert_eq!(fallback, builderforce_dir().join("leaf.json"));
        assert!(fallback.parent().unwrap().ends_with(".builderforce"));
        std::env::set_var(var, "/elsewhere/x");
        assert_eq!(env_or_home(var, "leaf.json"), PathBuf::from("/elsewhere/x"));
        std::env::remove_var(var);
    }

    #[test]
    fn regression_a_blank_override_is_ignored_and_a_padded_one_trimmed() {
        assert_eq!(override_path(None), None);
        assert_eq!(override_path(Some("")), None);
        assert_eq!(override_path(Some("  \t ")), None, "blank, as the TS store rule");
        assert_eq!(override_path(Some("  /store/models \n")), Some(PathBuf::from("/store/models")));
        let var = "BF_HOME_TEST_BLANK_OVERRIDE";
        std::env::set_var(var, "   ");
        assert_eq!(env_or_home(var, "models"), builderforce_dir().join("models"));
        std::env::remove_var(var);
    }

    #[test]
    fn regression_canonicalize_strips_the_verbatim_prefix_but_keeps_unc() {
        assert_eq!(without_verbatim_prefix(PathBuf::from(r"\\?\C:\store\m.gguf")), PathBuf::from(r"C:\store\m.gguf"));
        let unc = PathBuf::from(r"\\?\UNC\server\share\m.gguf");
        assert_eq!(without_verbatim_prefix(unc.clone()), unc);
        assert_eq!(without_verbatim_prefix(PathBuf::from("/store/m.gguf")), PathBuf::from("/store/m.gguf"));
        let dir = tempfile::tempdir().unwrap();
        let canon = canonicalize(dir.path()).unwrap();
        assert!(!canon.to_string_lossy().starts_with(r"\\?\"), "{}", canon.display());
        assert_eq!(std::fs::canonicalize(&canon).unwrap(), std::fs::canonicalize(dir.path()).unwrap());
    }

    #[test]
    fn regression_one_same_file_rule_and_an_explicit_hard_link_variant() {
        // regression: the store walk (`same_dir`) and the Ollama import (`same_file`) each
        // carried their own copy, with different fallbacks off Unix.
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a"), dir.path().join("b"));
        std::fs::write(&a, b"one").unwrap();
        std::fs::write(&b, b"other").unwrap();
        assert!(same_file(&a, &dir.path().join(".").join("a")).unwrap(), "one file, two spellings");
        assert!(!same_file(&a, &b).unwrap());
        assert!(!same_file_or_hard_link(&a, &b).unwrap(), "different sizes are never one file");
        let link = dir.path().join("hard");
        std::fs::hard_link(&a, &link).unwrap();
        assert!(same_file_or_hard_link(&link, &a).unwrap(), "a hard link is its target");
        assert_eq!(same_file(&link, &a).unwrap(), cfg!(unix), "the plain rule sees a hard link only on Unix");
        assert!(same_file(&dir.path().join("missing"), &a).is_err(), "a missing path is an error, never false");
    }

    #[cfg(unix)]
    #[test]
    fn regression_two_links_to_one_folder_are_one_file_but_two_links() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a"), dir.path().join("b"));
        for link in [&a, &b] {
            std::os::unix::fs::symlink(dir.path(), link).unwrap();
        }
        assert!(same_file(&a, &b).unwrap());
        assert!(!same_link(&a, &b).unwrap());
        assert!(same_link(&a, &dir.path().join(".").join("a")).unwrap(), "one link, two spellings");
    }

    #[test]
    fn regression_write_private_replaces_the_file_for_this_user_only() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("d.json");
        write_private(&path, b"first, longer").unwrap();
        write_private(&path, b"second").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"second");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }
}
