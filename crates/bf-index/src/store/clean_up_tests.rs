//! The time that counts, and the work a clean-up takes.

use super::super::vectors::tests::one_chunk;
use super::*;
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};

const MINE: &str = "test/hash-64";
const OTHER: &str = "other";
const NOW: i64 = 1_800_000_000;
const DAY: i64 = 24 * 3600;

/// One round of a build that uses MINE: is OTHER unused after it, and may this round delete?
fn round(store: &Store, now: i64) -> (bool, bool) {
    let round = store.observe(now).unwrap();
    store.use_recipe(MINE).unwrap();
    (!store.unused_recipes(round.observed).unwrap().is_empty(), round.usual)
}

/// MINE and OTHER in use at [`NOW`].
fn used() -> Store {
    let store = one_chunk([MINE, OTHER]);
    assert_eq!(round(&store, NOW), (false, true));
    store
}

#[test]
fn an_unused_recipe_is_kept_for_the_whole_time_and_no_longer() {
    let store = used();
    for day in 1..=14 {
        assert_eq!(round(&store, NOW + day * DAY), (false, true), "day {day}");
    }
    assert_eq!(round(&store, NOW + 14 * DAY + 1), (true, true));
}

#[test]
fn regression_a_wrong_clock_that_is_put_right_ends_no_recipe() {
    // regression: dates were shifted to a wrong clock's, and lay weeks back once it was right.
    for wrong in [NOW - 400 * DAY, NOW + 400 * DAY] {
        let store = used();
        assert_eq!(round(&store, wrong), (false, false), "the clock goes wrong");
        store.use_recipe("opened meanwhile").unwrap();
        assert_eq!(round(&store, NOW + 60), (false, false), "and is put right");
        assert_eq!(round(&store, NOW + 120), (false, true));
    }
}

#[test]
fn regression_a_jump_forward_counts_as_one_long_night() {
    // regression: 15 days asleep, or a clock set forward, deleted the other recipe at once.
    let store = used();
    assert_eq!(round(&store, NOW + 15 * DAY), (false, false));
    let day = |n: i64| NOW + 15 * DAY + n * DAY;
    for n in 1..=12 {
        assert_eq!(round(&store, day(n)), (false, true), "day {n}");
    }
    assert_eq!(round(&store, day(13)), (true, true), "a day and a half, and thirteen");
}

#[test]
fn an_app_opened_once_a_week_still_cleans_up() {
    let store = used();
    let end = (1..60).find(|week| round(&store, NOW + week * 7 * DAY).0);
    assert_eq!(end, Some(10), "a day and a half each");
}

/// `n` chunks with a vector each under MINE and under OTHER, whose time is over, and `n`
/// vectors without a chunk. SQLite's steps to delete what is not wanted, in batches of 20.
fn steps_to_clean(n: i64) -> i64 {
    let store = Store::in_memory().unwrap();
    store.use_recipe(MINE).unwrap();
    store.use_recipe(OTHER).unwrap();
    let count = format!("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < {n})");
    store
        .conn
        .execute_batch(&format!(
            "INSERT INTO chunks(id, path, start_line, end_line, kind, text) {count} SELECT i, 'a', 1, 1, 'x', 't' FROM n;
             INSERT INTO vectors {count} SELECT r.id, i, x'00', x'00' FROM n, recipes r;
             INSERT INTO vectors {count} SELECT 1, {n} + i, x'00', x'00' FROM n;
             UPDATE recipes SET used_at = -{KEEP_UNUSED_SECS} - 1 WHERE fingerprint = '{OTHER}';"
        ))
        .unwrap();
    store.steps.set(0);
    let (mut after, mut orphans) = (i64::MIN, 0);
    while let Some((last, deleted)) = store.delete_orphans(after, 20).unwrap() {
        (after, orphans) = (last, orphans + deleted as i64);
    }
    let mut unused = 0;
    for recipe in store.unused_recipes(0).unwrap() {
        loop {
            match store.delete_unused(recipe, 0, 20).unwrap() {
                0 => break,
                deleted => unused += deleted as i64,
            }
        }
    }
    assert_eq!((orphans, unused, store.embedded(MINE).unwrap() as i64), (n, n, n));
    store.steps.get()
}

/// Longer than either thread takes to get to the other, on any machine.
const MEETING_WAIT: Duration = Duration::from_secs(30);

/// A progress handler that holds its connection up from the first moment it keeps `other`
/// from writing: it says so to `held`, and goes on soon after `met` hears of a write that was
/// kept out. When none comes, it interrupts the work.
fn hold_the_lock(other: rusqlite::Connection, held: Sender<()>, met: Receiver<()>) -> impl FnMut() -> bool + Send {
    other.busy_timeout(Duration::ZERO).unwrap();
    let mut was_held = false;
    move || {
        if was_held {
            return false;
        }
        let tried = other.execute_batch("BEGIN IMMEDIATE; ROLLBACK");
        was_held = tried.is_err_and(|e| e.sqlite_error_code() == Some(rusqlite::ErrorCode::DatabaseBusy));
        if !was_held {
            return false;
        }
        if held.send(()).is_err() || met.recv_timeout(MEETING_WAIT).is_err() {
            return true;
        }
        // Time for the next write to find the lock too. A test thread that is slower than this
        // only skips the wait: its write succeeds at once, and the test does not fail for that.
        std::thread::sleep(Duration::from_millis(100));
        false
    }
}

#[test]
fn a_writer_that_meets_a_running_vacuum_waits_for_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("i.db");
    let connect = || rusqlite::Connection::open(&db).unwrap();
    let writer = connect();
    // An old release's file, which cannot give its pages back in steps.
    writer.execute_batch("CREATE TABLE old(b)").unwrap();
    drop(Store::open(&db).unwrap());

    // The pragma before the vacuum takes no lock, so the lock that is met is the vacuum's.
    writer.execute_batch("BEGIN IMMEDIATE").unwrap();
    let pragma = connect();
    pragma.busy_timeout(Duration::ZERO).unwrap();
    pragma.execute_batch("PRAGMA auto_vacuum=INCREMENTAL").unwrap();
    drop(pragma);
    writer.execute_batch("ROLLBACK").unwrap();

    let (held, is_held) = channel();
    let (met, is_met) = channel();
    let conn = connect();
    conn.progress_handler(1, Some(hold_the_lock(connect(), held, is_met)));
    let vacuum = std::thread::spawn(move || vacuum_over(&conn));
    if let Err(missed) = is_held.recv_timeout(MEETING_WAIT) {
        // The sender goes when the vacuum is over, and only then is there a result to show.
        let ended = (missed == RecvTimeoutError::Disconnected).then(|| vacuum.join());
        panic!("the vacuum never kept a write out: {ended:?}");
    }

    let write = || writer.execute("INSERT OR REPLACE INTO meta VALUES('written', '1')", []);
    writer.busy_timeout(Duration::ZERO).unwrap();
    assert_eq!(write().unwrap_err().sqlite_error_code(), Some(rusqlite::ErrorCode::DatabaseBusy));
    // SQLite's own wait, as every release uses it; longer than any machine needs.
    writer.busy_timeout(MEETING_WAIT).unwrap();
    met.send(()).unwrap();
    write().unwrap();
    vacuum.join().unwrap().unwrap();

    let store = Store::open(&db).unwrap();
    assert_eq!(store.meta("written").unwrap().as_deref(), Some("1"));
    assert!(store.space().unwrap().in_steps);
}

#[test]
fn regression_writing_the_log_back_does_not_wait_for_another_process() {
    // regression: it waited up to 30 seconds, and the searches of this process with it.
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("i.db");
    let store = Store::open(&db).unwrap();
    let writer = rusqlite::Connection::open(&db).unwrap();
    writer.execute_batch("BEGIN IMMEDIATE").unwrap();
    let start = std::time::Instant::now();
    store.write_log_back().unwrap();
    let waited = start.elapsed();
    assert!(waited < super::super::BUSY_WAIT / 3, "{waited:?}");
    let wait: u64 = store.conn.query_row("PRAGMA busy_timeout", [], |r| r.get(0)).unwrap();
    assert_eq!(Duration::from_millis(wait), super::super::BUSY_WAIT, "the other writes wait as before");
}

#[test]
fn free_pages_go_as_many_at_a_time_as_asked_for() {
    let store = Store::in_memory().unwrap();
    store.conn.execute_batch("CREATE TABLE t(b); INSERT INTO t VALUES(zeroblob(400000)); DELETE FROM t;").unwrap();
    let pages = || store.conn.query_row("PRAGMA freelist_count", [], |r| r.get::<_, usize>(0)).unwrap();
    let free = pages();
    assert!(store.space().unwrap().in_steps && free > 50);
    assert_eq!((store.free_pages(10).unwrap(), pages()), (10, free - 10));
    assert_eq!((store.free_pages(1000).unwrap(), pages()), (free - 10, 0));
    assert_eq!(store.free_pages(10).unwrap(), 0);
}

#[test]
fn regression_the_work_of_a_clean_up_grows_with_the_index_not_with_its_square() {
    // regression: every batch looked at the whole table for vectors without a chunk.
    let (small, large) = (steps_to_clean(500), steps_to_clean(4_000));
    assert!(large < small * 10, "8 times the vectors took {large} steps instead of {small}");
}
