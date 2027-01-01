use bfi_runtime::digest::digest_reader;

use super::super::test_server::{Reply, TestServer};
use super::*;

const BODY: &[u8] = b"GGUF and the rest of a model file"; // 33 bytes
const WHOLE: Reply = ("200 OK\r\nContent-Length: 33", BODY);

fn sha(bytes: &[u8]) -> String {
    digest_reader(bytes, &DigestAlg::Sha256).unwrap().0
}

/// [`BODY`] at `url`, as the Hub lists it.
fn remote(url: &str) -> RemoteFile {
    RemoteFile { path: "m.gguf".into(), url: url.into(), size: Some(BODY.len() as u64), sha256: Some(sha(BODY)) }
}

/// A folder to pull `m.gguf` into, its partial holding `held`.
fn started(held: &[u8]) -> (tempfile::TempDir, PathBuf, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("m.gguf");
    let partial = partial_path(&remote(""), &dest);
    if !held.is_empty() {
        fs::write(&partial, held).unwrap();
    }
    (dir, dest, partial)
}

/// Pull with the partial holding `held` from a server that gives `replies`: the outcome,
/// the ranges asked for, and the partial and the file left behind.
type Pulled = (Result<PathBuf>, Vec<Option<String>>, Option<Vec<u8>>, Option<Vec<u8>>);
fn pull(held: &[u8], replies: Vec<Reply>) -> Pulled {
    let (_dir, dest, partial) = started(held);
    let server = TestServer::replying(replies);
    let outcome = download_resumable(&remote(&server.url), &dest);
    (outcome, server.ranges(), fs::read(partial).ok(), fs::read(dest).ok())
}

fn error(outcome: Result<PathBuf>) -> String {
    format!("{:#}", outcome.unwrap_err())
}

#[test]
fn a_fresh_pull_is_the_file_and_a_second_one_asks_for_nothing() {
    let (_dir, dest, partial) = started(b"");
    let server = TestServer::replying(vec![WHOLE]);
    let remote = remote(&server.url);
    assert_eq!(download_resumable(&remote, &dest).unwrap(), dest);
    assert_eq!(server.ranges(), [None]);
    assert_eq!(fs::read(&dest).unwrap(), BODY);
    assert!(!partial.exists());
    // The server is gone: a request would fail.
    assert_eq!(download_resumable(&remote, &dest).unwrap(), dest, "already present");
}

#[test]
fn a_resumed_pull_asks_for_the_rest_and_hashes_both_parts() {
    let rest: Reply = ("206 Partial Content\r\nContent-Range: bytes 10-32/33", &BODY[10..]);
    let (outcome, ranges, partial, file) = pull(&BODY[..10], vec![rest]);
    outcome.unwrap();
    assert_eq!(ranges, [Some("bytes=10-".to_string())]);
    assert_eq!((partial, file.as_deref()), (None, Some(BODY)));
}

#[test]
fn a_server_that_ignores_the_range_restarts_the_file() {
    let (outcome, ranges, partial, file) = pull(b"old bytes", vec![WHOLE]);
    outcome.unwrap();
    assert_eq!(ranges, [Some("bytes=9-".to_string())]);
    assert_eq!((partial, file.as_deref()), (None, Some(BODY)));
}

#[test]
fn regression_a_resume_at_another_place_is_refused_and_writes_nothing() {
    // regression: any 206 was written behind what was held, wherever its bytes were from.
    for head in ["206 Partial Content\r\nContent-Range: bytes 0-32/33", "206 Partial Content"] {
        let (outcome, _, partial, file) = pull(&BODY[..10], vec![(head, BODY)]);
        let err = error(outcome);
        assert!(err.contains("Content-Range"), "{err}");
        assert_eq!((partial.as_deref(), file), (Some(&BODY[..10]), None));
    }
}

const PAST_THE_END: Reply = ("416 Range Not Satisfiable\r\nContent-Length: 0", b"");

/// [`pull`] of a file the Hub lists without a size, and with `sha256`.
fn pull_unsized(held: &[u8], sha256: Option<String>, replies: Vec<Reply>) -> Pulled {
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("m.gguf");
    let server = TestServer::replying(replies);
    let remote = RemoteFile { size: None, sha256, ..remote(&server.url) };
    let partial = partial_path(&remote, &dest);
    fs::write(&partial, held).unwrap();
    let outcome = download_resumable(&remote, &dest);
    (outcome, server.ranges(), fs::read(partial).ok(), fs::read(dest).ok())
}

#[test]
fn regression_a_finished_partial_of_a_file_of_unknown_size_is_not_asked_for_past_its_end() {
    // regression: the server answered 416 to every later pull, and each failed.
    let (outcome, ranges, partial, file) = pull_unsized(BODY, Some(sha(BODY)), vec![]);
    outcome.unwrap();
    assert_eq!((ranges, partial, file.as_deref()), (vec![], None, Some(BODY)), "known by its sha256");
}

#[test]
fn regression_a_range_past_the_end_starts_the_file_over_once() {
    let asked = [Some("bytes=33-".to_string()), None];
    for (held, sha256) in [(BODY, None), ([b'x'; 33].as_slice(), Some(sha(BODY)))] {
        let (outcome, ranges, partial, file) = pull_unsized(held, sha256.clone(), vec![PAST_THE_END, WHOLE]);
        outcome.unwrap();
        assert_eq!((ranges.as_slice(), partial, file.as_deref()), (asked.as_slice(), None, Some(BODY)));

        // A server that always says so is asked twice, not for ever.
        let (outcome, ranges, partial, file) = pull_unsized(held, sha256, vec![PAST_THE_END, PAST_THE_END]);
        let err = error(outcome);
        assert!(err.contains("416"), "{err}");
        assert_eq!((ranges.as_slice(), partial.as_deref(), file), (asked.as_slice(), Some(held), None));
    }
}

#[test]
fn regression_a_finished_partial_of_a_file_nothing_is_known_of_is_whole_when_the_server_says_its_length() {
    // regression: with neither a size nor a sha256, it was downloaded again at each pull.
    let long_33: Reply = ("416 X\r\nContent-Range: bytes */33\r\nContent-Length: 0", b"");
    let long_40: Reply = ("416 X\r\nContent-Range: bytes */40\r\nContent-Length: 0", b"");
    let resumed = Some("bytes=33-".to_string());
    let (outcome, ranges, partial, file) = pull_unsized(BODY, None, vec![long_33]);
    outcome.unwrap();
    assert_eq!((ranges, partial, file.as_deref()), (vec![resumed.clone()], None, Some(BODY)));

    // Another length is another file's, and a sha256 that does not match decides over the length.
    for (sha256, reply) in [(None, long_40), (Some(sha(BODY)), long_33)] {
        let (outcome, ranges, partial, file) = pull_unsized(&[b'x'; 33], sha256, vec![reply, WHOLE]);
        outcome.unwrap();
        assert_eq!((ranges, partial, file.as_deref()), (vec![resumed.clone(), None], None, Some(BODY)));
    }
}

#[test]
fn a_file_long_enough_to_wait_for_is_named_before_it_is_checked() {
    let file = Path::new("m.gguf");
    assert_eq!(checking_line(file, PROGRESS_BYTES).as_deref(), Some("checking m.gguf ..."));
    assert_eq!(checking_line(file, PROGRESS_BYTES - 1), None);
}

#[test]
fn a_short_body_is_kept_to_resume_whether_or_not_its_length_was_promised() {
    for head in ["200 OK", "200 OK\r\nContent-Length: 33"] {
        let (outcome, _, partial, file) = pull(b"", vec![(head, &BODY[..20])]);
        assert!(outcome.is_err(), "{head}");
        assert_eq!((partial.as_deref(), file), (Some(&BODY[..20]), None), "{head}");
    }
}

#[test]
fn a_body_past_the_files_length_is_refused() {
    let (outcome, _, _, file) = pull(b"", vec![("200 OK", b"GGUF and the rest of a model file and more")]);
    let err = error(outcome);
    assert!(err.contains("more than the file's 33 bytes"), "{err}");
    assert_eq!(file, None);
}

#[test]
fn regression_a_corrupt_download_is_not_kept_to_fail_every_later_pull() {
    // regression: a full-size partial with the wrong hash stayed, and each pull hashed it
    // whole and failed again. A full one is judged without a request.
    let (outcome, ranges, partial, file) = pull(&[b'x'; 33], vec![]);
    let err = error(outcome);
    assert!(err.starts_with("sha256 mismatch for "), "{err}");
    assert_eq!((ranges, partial, file), (vec![], None, None));
}

#[test]
fn regression_only_one_pull_of_a_file_runs_at_a_time() {
    // regression: two pulls wrote one partial, each hashing only what it had received: a
    // corrupt file was promoted as verified, or a good one removed.
    let (_dir, dest, partial) = started(&BODY[..10]);
    let running = lock(&dest).unwrap();
    let err = error(download_resumable(&remote("http://127.0.0.1:1/never-asked"), &dest));
    assert!(err.starts_with("another bfi pull of this file is running"), "{err}");
    assert_eq!(fs::read(&partial).unwrap(), &BODY[..10], "untouched");
    drop(running);
    lock(&dest).expect("free once the pull ends");
    lock(&dest.with_file_name("other.gguf")).expect("another file has its own");
}

#[test]
fn regression_a_partial_that_grew_after_it_was_measured_is_never_promoted_as_something_else() {
    let (_dir, dest, path) = started(&BODY[..10]);
    let foreign = |bytes: &[u8]| File::options().append(true).open(&path).unwrap().write_all(bytes).unwrap();
    let open = || File::options().read(true).write(true).open(&path).unwrap();
    // Grown before the body: what was not measured is dropped, and written over.
    let file = open();
    foreign(b"from another writer");
    let mut partial = Partial::hashed(path.clone(), file, 10).unwrap();
    partial.receive(&BODY[10..], Some(33), &Cancel::new()).unwrap();
    assert_eq!(fs::read(&path).unwrap(), BODY);
    // Grown after it: the hash is right for the bytes received, the file is not.
    foreign(b"!");
    let err = format!("{:#}", partial.promote(&dest, Some(&sha(BODY)), &Cancel::new()).unwrap_err());
    assert!(err.contains("is 34 bytes, 33 were downloaded"), "{err}");
    assert!(!dest.exists());
    // Shrunk while it was measured.
    assert!(Partial::hashed(path.clone(), open(), 99).is_err());
}

#[test]
fn a_finished_download_replaces_an_older_file_and_a_failed_rename_leaves_it() {
    let (dir, dest, path) = started(BODY);
    fs::write(&dest, b"older").unwrap();
    Partial::open(path.clone(), Some(33)).unwrap().promote(&dest, None, &Cancel::new()).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), BODY);
    // Nothing renames a file over a folder with something in it.
    let folder = dir.path().join("folder.gguf");
    fs::create_dir(&folder).unwrap();
    fs::write(folder.join("kept"), b"kept").unwrap();
    fs::write(&path, BODY).unwrap();
    assert!(Partial::open(path.clone(), Some(33)).unwrap().promote(&folder, None, &Cancel::new()).is_err());
    assert_eq!(fs::read(folder.join("kept")).unwrap(), b"kept");
    assert_eq!(fs::read(&path).unwrap(), BODY, "and the download, for the next pull");
}

#[test]
fn regression_a_partial_is_named_by_the_file_it_is_a_part_of() {
    // regression: a file replaced on the server resumed behind the old one's bytes.
    let dest = Path::new("store").join("Q4_K.M.gguf");
    let named = |sha256: Option<&str>| {
        let remote = RemoteFile { sha256: sha256.map(str::to_string), ..remote("") };
        partial_path(&remote, &dest).file_name().unwrap().to_str().unwrap().to_string()
    };
    assert_eq!(named(Some("sha256:ABCDEF0123456789ffff")), "Q4_K.M.abcdef0123456789.gguf.partial");
    assert_eq!(named(Some("../..")), "Q4_K.M.gguf.partial", "only hex digits reach the name");
    assert_eq!(named(None), "Q4_K.M.gguf.partial");
}

#[test]
fn a_present_file_is_its_size_and_its_hash() {
    let (_dir, dest, _) = started(b"");
    let listed = |size, sha256| RemoteFile { size, sha256, ..remote("") };
    let whole = Some(BODY.len() as u64);
    assert!(!is_present(&listed(whole, None), &dest).unwrap(), "not there");
    fs::write(&dest, BODY).unwrap();
    assert!(is_present(&listed(whole, Some(format!("sha256:{}", sha(BODY).to_uppercase()))), &dest).unwrap());
    assert!(!is_present(&listed(whole, Some(sha(b"other"))), &dest).unwrap());
    assert!(!is_present(&listed(Some(1), None), &dest).unwrap());
    assert!(!is_present(&listed(None, None), &dest).unwrap(), "an unknown size is fetched");
}

#[test]
fn a_cancelled_download_never_asks_and_never_promotes() {
    let (_dir, dest, partial) = started(b"");
    let cancel = Cancel::new();
    cancel.cancel();
    // No server listens: a request would fail, and none is made.
    let err = error(download_resumable_cancelling(&remote("http://127.0.0.1:1/never-asked"), &dest, &cancel));
    assert!(err.contains("cancelled"), "{err}");
    assert!(!dest.exists() && !partial.exists(), "nothing was downloaded or published");
}

#[test]
fn a_download_cancelled_as_it_ends_keeps_the_checked_partial_unpublished() {
    let (_dir, dest, partial) = started(b"");
    let server = TestServer::replying(vec![WHOLE]);
    let cancel = Cancel::new();
    let whole = fetched(&remote(&server.url), &dest, &cancel).unwrap();
    cancel.cancel();
    // Every byte is down and checked; the cancel still keeps the file's name from it.
    let err = error(whole.promote(&dest, Some(&sha(BODY)), &cancel).map(|()| dest.clone()));
    assert!(err.contains("cancelled"), "{err}");
    assert!(!dest.exists(), "never published");
    assert_eq!(fs::read(&partial).unwrap(), BODY, "the checked partial stays for the next pull");
    // Which goes on from it: no server listens, and the file is published from the partial.
    assert_eq!(download_resumable(&remote("http://127.0.0.1:1/never-asked"), &dest).unwrap(), dest);
    assert_eq!(fs::read(&dest).unwrap(), BODY);
}

#[test]
fn regression_a_failed_download_says_whether_the_hub_or_another_pull_is_why() {
    // regression: the server told these apart by words in their messages.
    let replies: [Reply; 4] = [("500 X", b""), ("200 OK", &BODY[..20]), ("200 OK", b"GGUF and the rest of a model file and more"), ("200 OK", &[b'x'; 33])];
    for reply in replies {
        let err = pull(b"", vec![reply]).0.unwrap_err();
        assert!(matches!(StoreError::in_chain(&err), Some(StoreError::Upstream(_))), "{err:?}");
    }
    let moved = pull(&BODY[..10], vec![("206 X\r\nContent-Range: bytes 0-32/33", BODY)]).0.unwrap_err();
    assert!(matches!(StoreError::in_chain(&moved), Some(StoreError::Upstream(_))), "{moved:?}");

    let (_dir, dest, _) = started(b"");
    let _running = lock(&dest).unwrap();
    let err = download_resumable(&remote("http://127.0.0.1:1/never-asked"), &dest).unwrap_err();
    assert!(matches!(StoreError::in_chain(&err), Some(StoreError::Busy(_))), "{err:?}");
}

#[test]
fn a_download_that_cannot_be_written_is_not_the_hubs_fault() {
    let (_dir, _dest, path) = started(b"GGUF");
    // Open to read alone: whatever arrives cannot be written.
    let mut partial = Partial::hashed(path.clone(), File::open(&path).unwrap(), 4).unwrap();
    let err = partial.receive(&BODY[4..], Some(33), &Cancel::new()).unwrap_err();
    assert_eq!(StoreError::in_chain(&err), None, "{err:?}");
}

#[test]
fn regression_a_disk_that_fills_up_is_no_room_and_any_other_write_error_is_not() {
    let kind = |kind: ErrorKind| StoreError::in_chain(&write_failed(Path::new("m.partial"), kind.into())).cloned();
    assert!(matches!(kind(ErrorKind::StorageFull), Some(StoreError::NoRoom(said)) if said.contains("m.partial")));
    assert_eq!(kind(ErrorKind::PermissionDenied), None);
}
