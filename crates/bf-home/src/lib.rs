//! `~/.builderforce` — the one per-user state directory every Builderforce service keeps
//! its files under (the desktop context service, the bfi server, the model store), and
//! the one user-only write its discovery files use.

use std::path::{Path, PathBuf};

/// `~/.builderforce` (`./.builderforce` when the OS reports no home directory).
pub fn builderforce_dir() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from(".")).join(".builderforce")
}

/// The path in the environment variable `var` when it is set, else
/// `~/.builderforce/<leaf>`.
pub fn env_or_home(var: &str, leaf: &str) -> PathBuf {
    if let Ok(p) = std::env::var(var) {
        return PathBuf::from(p);
    }
    builderforce_dir().join(leaf)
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
