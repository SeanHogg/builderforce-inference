//! What keeps the clean-up from its work, and what does not.

use super::*;
use crate::embed::stub::HashEmbedder;
use crate::index::vectors::tests::{left, old_file, open, sql, three_sets, write, DAY};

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
fn regression_a_closed_index_ends_its_clean_up() {
    // regression: it deleted to the end, and the removal of its workspace gave up waiting.
    const ROWS: &str = "WITH RECURSIVE n(i) AS (SELECT 1001 UNION ALL SELECT i + 1 FROM n WHERE i < 9000)";
    const OF_OTHER: &str = "(SELECT id FROM recipes WHERE fingerprint = 'other')";
    let vectors = format!("INSERT INTO vectors {ROWS} SELECT {OF_OTHER}, i, x'00', x'00' FROM n;");
    let chunks = |embedding: &str| {
        let columns = "id, path, start_line, end_line, kind, text, embedding";
        format!("INSERT INTO chunks({columns}) {ROWS} SELECT i, 'a', 1, 1, 'x', 't', {embedding} FROM n;")
    };
    // Each loop: what it deletes, whether that has to get old first, and how to count it.
    for (rows, old, left) in [
        (vectors.clone(), false, "SELECT COUNT(*) FROM vectors WHERE chunk > 1000"),
        (chunks("NULL") + &vectors, true, "SELECT COUNT(*) FROM vectors WHERE chunk > 1000"),
        (chunks("x'00'"), true, "SELECT COUNT(*) FROM chunks WHERE id > 1000 AND embedding IS NOT NULL"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let index = three_sets(dir.path(), 1);
        let file = sql(dir.path());
        let left = || file.query_row(left, [], |r| r.get::<_, usize>(0)).unwrap();
        let (days, start) = (if old { 15 } else { 0 }, now());
        file.execute_batch(&rows).unwrap();
        for day in 0..days {
            index.clean_up_at(start + day * DAY).unwrap();
        }
        assert_eq!(left(), 8000);
        std::thread::scope(|s| {
            let clean_up = s.spawn(|| index.clean_up_at(start + days * DAY).unwrap());
            while left() == 8000 && !clean_up.is_finished() {
                std::thread::sleep(Duration::from_millis(1));
            }
            index.close();
        });
        assert!((1..8000).contains(&left()), "{} left: {rows}", left());
    }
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
fn regression_a_disk_nothing_is_known_of_puts_the_shrinking_off_and_is_no_error() {
    let dir = tempfile::tempdir().unwrap();
    old_file(dir.path());
    let index = three_sets(dir.path(), 100);
    let start = now();
    for day in 0..=17 {
        let done = index.clean_up_with(start + day * DAY, |_| Err(anyhow::anyhow!("no disk found"))).unwrap();
        assert!(!done.vacuumed, "day {day}");
    }
    assert!(index.no_room.stands(), "and it is said");
    assert!(index.clean_up_with(start + 18 * DAY, |_| Ok(u64::MAX)).unwrap().vacuumed);
}

#[test]
fn the_disk_of_the_temporary_files_is_known() {
    let temp = sqlite_temp_dir();
    assert!(temp.is_dir(), "{}", temp.display());
    // Nothing is known of a memory file system, where some have it: then the disk of this
    // crate's folder shows that the question is answered at all.
    let free = free_disk_space(&temp).or_else(|_| free_disk_space(Path::new(env!("CARGO_MANIFEST_DIR"))));
    assert!(free.unwrap() > 0);
}
