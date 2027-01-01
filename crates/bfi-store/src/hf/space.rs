//! Whether the disk has the room for a pull, asked before anything is downloaded: a pull that
//! cannot fit would else fill the disk, and fail only then.

use std::path::Path;

use anyhow::{bail, Result};
use bfi_runtime::format_bytes;

use super::download::partial_path;
use super::RemoteFile;
use crate::StoreError;

/// Refuse a pull of `wanted` (each file, and where it goes) that the disk has no room for.
/// One whose sizes or whose disk nothing is known of goes on.
pub(super) fn check_room(wanted: &[(&RemoteFile, &Path)]) -> Result<()> {
    check_room_by(wanted, bf_home::free_disk_space)
}

fn check_room_by(wanted: &[(&RemoteFile, &Path)], free_space: impl FnOnce(&Path) -> Result<u64>) -> Result<()> {
    let needed = wanted.iter().map(|(file, dest)| left_to_write(file, dest)).fold(0, u64::saturating_add);
    let Some((_, dest)) = wanted.first().filter(|_| needed > 0) else { return Ok(()) };
    match free_space(dest) {
        Ok(free) => check_fits(needed, free, dest),
        Err(e) => {
            eprintln!("the free disk space is not known ({e:#}); pulling all the same");
            Ok(())
        }
    }
}

/// The bytes of `file` that its partial does not hold yet; none for one of unknown size.
fn left_to_write(file: &RemoteFile, dest: &Path) -> u64 {
    let held = partial_path(file, dest).metadata().map_or(0, |partial| partial.len());
    file.size.unwrap_or(0).saturating_sub(held)
}

fn check_fits(needed: u64, free: u64, dest: &Path) -> Result<()> {
    if needed <= free {
        return Ok(());
    }
    let folder = dest.parent().unwrap_or(dest).display();
    bail!(StoreError::NoRoom(format!(
        "no room for this pull in {folder}: it needs {} more and the disk has {} free",
        format_bytes(needed),
        format_bytes(free)
    )))
}

#[cfg(test)]
mod tests {
    use anyhow::anyhow;

    use super::*;

    fn listed(size: Option<u64>) -> RemoteFile {
        RemoteFile { path: "m.gguf".into(), url: String::new(), size, sha256: None }
    }

    #[test]
    fn regression_a_pull_needs_the_room_of_all_its_files_less_what_their_partials_hold() {
        // regression: nothing asked, and a pull too large filled the disk before it failed.
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a.gguf"), dir.path().join("b.gguf"));
        let (file, unsized_file) = (listed(Some(2048)), listed(None));
        let wanted = [(&file, a.as_path()), (&file, b.as_path()), (&unsized_file, b.as_path())];
        check_room_by(&wanted, |_| Ok(4096)).expect("exactly enough");
        let refused = check_room_by(&wanted, |_| Ok(3072)).unwrap_err();
        assert!(matches!(StoreError::in_chain(&refused), Some(StoreError::NoRoom(_))), "{refused:?}");
        let said = refused.to_string();
        assert!(said.contains("4.00 KiB") && said.contains("3.00 KiB"), "{said}");

        std::fs::write(partial_path(&file, &a), [0; 1024]).unwrap();
        check_room_by(&wanted, |_| Ok(3072)).expect("the partial is there already");
    }

    #[test]
    fn a_pull_goes_on_when_nothing_is_known_or_nothing_is_left_to_write() {
        let dest = Path::new("m.gguf");
        check_room_by(&[(&listed(Some(1)), dest)], |_| Err(anyhow!("no disk found"))).unwrap();
        let never = |_: &Path| -> Result<u64> { panic!("asked for nothing") };
        check_room_by(&[(&listed(None), dest)], never).unwrap();
        check_room_by(&[], never).unwrap();
    }
}
