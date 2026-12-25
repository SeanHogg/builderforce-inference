//! What keeps the clean-up from its work, and what does not.

use super::*;
use crate::embed::stub::HashEmbedder;
use crate::index::vectors::tests::{left, old_file, open, three_sets, write, DAY};

#[test]
fn regression_an_edit_by_this_release_does_not_keep_the_old_column() {
    // regression: the edit took a vector out of the column, and that started its time again.
    let dir = tempfile::tempdir().unwrap();
    let index = three_sets(dir.path(), 3);
    let start = now();
    for day in 0..=16 {
        if (5..=13).contains(&day) {
            write(dir.path(), "f1.ts", &format!("edited{day}"));
            assert_eq!(index.reindex_paths(&[dir.path().join("f1.ts")]).unwrap(), 1);
        }
        index.clean_up_at(start + day * DAY).unwrap();
        let theirs = if day < 5 { 3 } else if day <= 14 { 2 } else { 0 };
        assert_eq!(left(dir.path())[2], theirs, "day {day}");
    }
}

#[test]
fn regression_two_services_that_only_clean_up_do_not_keep_an_old_file_large() {
    // regression: each round wrote its time, which was a write of another process to the
    // other service: neither ever found itself alone.
    let dir = tempfile::tempdir().unwrap();
    old_file(dir.path());
    let services = [three_sets(dir.path(), 100), open(dir.path(), HashEmbedder)];
    let start = now();
    let mut shrunk = Vec::new();
    for day in 0..=20 {
        // An hour apart: a round at the very same time would write nothing new.
        for (service, hour) in services.iter().zip(0..) {
            if service.clean_up_at(start + day * DAY + hour * 3600).unwrap().vacuumed {
                shrunk.push((day, hour));
            }
        }
    }
    // The second one deletes on day 14, an hour after the time is over.
    assert_eq!(shrunk, [(15, 1)], "in its next round");
    assert_eq!(left(dir.path()), [100, 0, 0]);
}

#[test]
fn a_full_disk_puts_the_shrinking_off_and_is_no_error() {
    let dir = tempfile::tempdir().unwrap();
    old_file(dir.path());
    let index = three_sets(dir.path(), 100);
    let start = now();
    for day in 0..=17 {
        assert!(!index.clean_up_with(start + day * DAY, |_| Ok(0)).unwrap().vacuumed, "day {day}");
        assert_eq!(index.no_room.stands(), day >= 15, "day {day}");
    }
    assert!(index.clean_up_with(start + 18 * DAY, |_| Ok(u64::MAX)).unwrap().vacuumed);
    assert!(!index.no_room.stands());
}

#[test]
fn the_disk_of_the_temporary_files_is_known() {
    assert!(free_disk_space(&sqlite_temp_dir()).unwrap() > 0);
}
