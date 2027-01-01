use bfi_gguf::writer::{write_split_gguf, TensorWrite};
use bfi_gguf::{lookup_type, GgufFile, TYPE_F32};
use bfi_runtime::digest::{digest_reader, DigestAlg};
use bfi_runtime::scan_store;

use super::super::test_server::{Reply, TestServer};
use super::super::match_quant_file;
use super::*;
use crate::{list_store, remove_from_store};

const FIRST: &str = "m-00001-of-00002.gguf";
const SECOND: &str = "m-00002-of-00002.gguf";

/// A model of two parts, tensor `a` of two floats in the first and `b` of three in the
/// second, for a server to give: what is served must live as long as the test does.
fn model() -> [&'static [u8]; 2] {
    let tensor = |name: &str, n: u64| {
        let data = vec![1; n as usize * 4];
        [TensorWrite { name: name.into(), dims: vec![n], ty: lookup_type(TYPE_F32).unwrap(), data }]
    };
    let files = write_split_gguf(&Default::default(), &[&tensor("a", 2), &tensor("b", 3)]).unwrap();
    let [first, second]: [Vec<u8>; 2] = files.try_into().unwrap();
    [first.leak(), second.leak()]
}

/// `parts` at `url`, in the folder of a repo, as the Hub lists them.
fn remote(url: &str, parts: [&[u8]; 2]) -> Vec<RemoteFile> {
    let named = [FIRST, SECOND].into_iter().zip(parts);
    named.map(|(name, bytes)| RemoteFile {
        path: format!("Q4/{name}"),
        url: url.into(),
        size: Some(bytes.len() as u64),
        sha256: Some(digest_reader(bytes, &DigestAlg::Sha256).unwrap().0),
    }).collect()
}

fn spec() -> ModelSpec {
    ModelSpec { repo: "org/m".into(), quant: None }
}

/// Pull `parts` into `store` from a server that gives `replies`: the outcome, and the ranges
/// asked for.
fn pull(store: &Path, parts: [&'static [u8]; 2], replies: Vec<Reply>) -> (Result<PathBuf>, Vec<Option<String>>) {
    let server = TestServer::replying(replies);
    let outcome = pull_into(store, &spec(), &remote(&server.url, parts));
    (outcome, server.ranges())
}

/// Pull `files` into `store`, each given to `on_file` as it is confirmed.
fn pull_confirming(store: &Path, files: &[RemoteFile], cancel: &Cancel, mut on_file: impl FnMut(&RemoteFile)) -> Result<PathBuf> {
    pull_into_watching(store, &spec(), files, cancel, |progress| {
        if let Progress::Confirmed { file } = progress {
            on_file(file);
        }
    })
}

/// The names of the models in `store`, and how many are refused.
fn listed(store: &Path) -> (Vec<String>, usize) {
    let scan = scan_store(store).unwrap();
    (scan.models.into_iter().map(|m| m.name).collect(), scan.refused.len())
}

#[test]
fn regression_a_pull_takes_every_part_and_the_model_is_one_until_it_is_removed() {
    // regression: only the file that was picked was pulled, a model no engine could load.
    let store = tempfile::tempdir().unwrap();
    let parts = model();
    let (outcome, ranges) = pull(store.path(), parts, parts.map(|part| ("200 OK", part)).into());
    let path = outcome.unwrap();
    assert_eq!(path, dest_path(store.path(), &spec(), FIRST));
    assert_eq!(ranges, [None, None]);
    let file = GgufFile::open(&path).unwrap();
    assert_eq!((file.tensor_bytes("a").unwrap().len(), file.tensor_bytes("b").unwrap().len()), (8, 12));
    drop(file);

    let models = list_store(store.path()).unwrap();
    let size: u64 = parts.iter().map(|part| part.len() as u64).sum();
    assert_eq!(models.iter().map(|m| (m.name.as_str(), m.size)).collect::<Vec<_>>(), [("m", size)]);
    // Pulled again, nothing is asked for: no server listens.
    pull_into(store.path(), &spec(), &remote("http://127.0.0.1:1/never-asked", parts)).unwrap();

    assert_eq!(remove_from_store(store.path(), "m").unwrap(), path);
    assert!(!path.exists() && !path.with_file_name(SECOND).exists());
    assert_eq!(listed(store.path()), (vec![], 0));
}

#[test]
fn a_pull_that_stops_leaves_no_model_and_the_next_one_goes_on_from_there() {
    let store = tempfile::tempdir().unwrap();
    let parts = model();
    let [first, second] = parts;
    let (outcome, _) = pull(store.path(), parts, vec![("200 OK", first), ("200 OK", &second[..10])]);
    assert!(format!("{:#}", outcome.unwrap_err()).contains("pull again to resume it"));
    assert_eq!(listed(store.path()), (vec![], 0), "not even a part of it");

    let head: &'static str = format!("206 Partial Content\r\nContent-Range: bytes 10-{}/{}", second.len() - 1, second.len()).leak();
    let (outcome, ranges) = pull(store.path(), parts, vec![(head, &second[10..])]);
    let path = outcome.unwrap();
    assert_eq!(ranges, [Some("bytes=10-".to_string())], "the first part is not asked for again");
    assert_eq!(fs::read(&path).unwrap(), first);
    assert_eq!(fs::read(path.with_file_name(SECOND)).unwrap(), second);
    assert_eq!(listed(store.path()), (vec!["m".to_string()], 0));
}

#[test]
fn a_corrupt_part_leaves_no_model() {
    let store = tempfile::tempdir().unwrap();
    let parts = model();
    let corrupt: &'static [u8] = vec![b'x'; parts[1].len()].leak();
    let (outcome, _) = pull(store.path(), parts, vec![("200 OK", parts[0]), ("200 OK", corrupt)]);
    let err = format!("{:#}", outcome.unwrap_err());
    assert!(err.starts_with("sha256 mismatch for ") && err.contains(SECOND), "{err}");
    assert_eq!(listed(store.path()), (vec![], 0));
}

#[test]
fn a_missing_or_replaced_part_alone_is_pulled_again() {
    let store = tempfile::tempdir().unwrap();
    let parts = model();
    let path = pull(store.path(), parts, parts.map(|part| ("200 OK", part)).into()).0.unwrap();
    let second = path.with_file_name(SECOND);
    for damage in [None, Some(b"an older one")] {
        match damage {
            None => fs::remove_file(&second).unwrap(),
            Some(older) => fs::write(&second, older).unwrap(),
        }
        let (outcome, ranges) = pull(store.path(), parts, vec![("200 OK", parts[1])]);
        assert_eq!((outcome.unwrap(), ranges), (path.clone(), vec![None]), "one request");
        assert_eq!((fs::read(&path).unwrap(), fs::read(&second).unwrap()), (parts[0].to_vec(), parts[1].to_vec()));
    }
}

#[test]
fn what_is_left_of_a_model_is_refused_and_can_be_removed() {
    let store = tempfile::tempdir().unwrap();
    let second = dest_path(store.path(), &spec(), SECOND);
    create_folder_of(&second).unwrap();
    fs::write(&second, b"GGUF").unwrap();
    assert_eq!(listed(store.path()), (vec![], 1));
    assert_eq!(remove_from_store(store.path(), "m").unwrap(), second);
    assert_eq!(listed(store.path()), (vec![], 0));
    assert!(remove_from_store(store.path(), "m").is_err());
}

#[test]
fn the_files_of_a_model_in_a_repo_are_all_its_parts() {
    let listing = |paths: &[&str]| -> Vec<RemoteFile> {
        let file = |path: &&str| RemoteFile { path: path.to_string(), url: String::new(), size: None, sha256: None };
        paths.iter().map(file).collect()
    };
    let (first, second) = (format!("Q4/{FIRST}"), format!("Q4/{SECOND}"));
    let paths = [second.clone(), "README.md".into(), first.clone()];
    assert_eq!(match_quant_file(&paths, None), Some(first.as_str()), "never a later part");
    assert_eq!(match_quant_file(&paths[..1], None), None);

    let files = all_files(&first, listing(&paths.each_ref().map(String::as_str)), "org/m").unwrap();
    assert_eq!(files.into_iter().map(|f| f.path).collect::<Vec<_>>(), [first.clone(), second.clone()]);
    let missing = all_files(&first, listing(&[first.as_str()]), "org/m").unwrap_err();
    assert_eq!(missing.to_string(), format!("org/m has no {second}, which the model needs"));
    let single = all_files("m.gguf", listing(&["m.gguf", "other.gguf"]), "org/m").unwrap();
    assert_eq!(single.len(), 1);
}

#[test]
fn regression_a_remote_estimate_has_the_weights_of_every_part() {
    // regression: `bfi fit` sized the picked file alone.
    let parts = model();
    let server = TestServer::replying(parts.map(|part| ("200 OK", part)).into());
    let header = crate::hf::header_from_remote(&remote(&server.url, parts)).unwrap();
    assert_eq!(header.weight_bytes().unwrap(), 20);
    assert_eq!(server.ranges().len(), 2);
}

#[test]
fn a_reporting_pull_names_every_file_once_and_a_failed_one_none_of_the_rest() {
    let parts = model();
    // A fresh pull reports both parts, each once.
    let store = tempfile::tempdir().unwrap();
    let server = TestServer::replying(parts.map(|part| ("200 OK", part)).into());
    let mut reported = Vec::new();
    pull_confirming(store.path(), &remote(&server.url, parts), &Cancel::new(), |file| reported.push(file.path.clone())).unwrap();
    assert_eq!(reported, [format!("Q4/{FIRST}"), format!("Q4/{SECOND}")]);

    // One that stops on the second part reports the first alone; the pull that goes on
    // reports each again as it is confirmed (the first from its partial, never asked for).
    let store = tempfile::tempdir().unwrap();
    let server = TestServer::replying(vec![("200 OK", parts[0]), ("200 OK", &parts[1][..10])]);
    let mut reported = Vec::new();
    let outcome = pull_confirming(store.path(), &remote(&server.url, parts), &Cancel::new(), |file| reported.push(file.path.clone()));
    assert!(format!("{:#}", outcome.unwrap_err()).contains("pull again to resume it"));
    assert_eq!(reported, [format!("Q4/{FIRST}")], "{reported:?}");
    let resumed = TestServer::replying(vec![("200 OK", parts[1])]);
    let mut reported = Vec::new();
    pull_confirming(store.path(), &remote(&resumed.url, parts), &Cancel::new(), |file| reported.push(file.path.clone())).unwrap();
    assert_eq!(reported, [format!("Q4/{FIRST}"), format!("Q4/{SECOND}")]);
    assert_eq!(resumed.ranges().len(), 1, "the second part alone was asked for");
}

#[test]
fn a_reporting_pull_of_a_present_model_reports_every_file() {
    let store = tempfile::tempdir().unwrap();
    let parts = model();
    let server = TestServer::replying(parts.map(|part| ("200 OK", part)).into());
    pull_into(store.path(), &spec(), &remote(&server.url, parts)).unwrap();
    let mut reported = Vec::new();
    // No server listens now: every file is confirmed from the store.
    pull_confirming(store.path(), &remote("http://127.0.0.1:1/never-asked", parts), &Cancel::new(), |file| reported.push(file.path.clone())).unwrap();
    assert_eq!(reported, [format!("Q4/{FIRST}"), format!("Q4/{SECOND}")]);
}

#[test]
fn a_pull_cancelled_as_its_last_part_lands_publishes_nothing_and_the_next_pull_resumes_it() {
    let store = tempfile::tempdir().unwrap();
    let parts = model();
    let server = TestServer::replying(parts.map(|part| ("200 OK", part)).into());
    let cancel = Cancel::new();
    let stop = cancel.clone();
    let mut reported = Vec::new();
    let outcome = pull_confirming(store.path(), &remote(&server.url, parts), &cancel, |file| {
        reported.push(file.path.clone());
        if reported.len() == 2 {
            // Too late to keep the bytes out — never too late to keep the model unpublished.
            stop.cancel();
        }
    });
    assert!(format!("{:#}", outcome.unwrap_err()).contains("cancelled"));
    assert_eq!(reported.len(), 2, "every byte arrived and checked before the stop");
    assert_eq!(listed(store.path()), (vec![], 0), "nothing published");

    // Both checked parts wait as partials: a pull with no server to ask resumes and publishes.
    let path = pull_into(store.path(), &spec(), &remote("http://127.0.0.1:1/never-asked", parts)).unwrap();
    assert_eq!(fs::read(&path).unwrap(), parts[0]);
    assert_eq!(fs::read(path.with_file_name(SECOND)).unwrap(), parts[1]);
    assert_eq!(listed(store.path()), (vec!["m".to_string()], 0));
}

#[test]
fn a_pull_cancelled_before_it_starts_never_asks_and_stores_nothing() {
    let store = tempfile::tempdir().unwrap();
    let parts = model();
    let cancel = Cancel::new();
    cancel.cancel();
    // No server listens: a request would fail, and none is made.
    let outcome = pull_confirming(store.path(), &remote("http://127.0.0.1:1/never-asked", parts), &cancel, |_| {});
    assert!(format!("{:#}", outcome.unwrap_err()).contains("cancelled"));
    assert_eq!(listed(store.path()), (vec![], 0));
    let first_partial = partial_path(&remote("", parts)[0], &dest_path(store.path(), &spec(), FIRST));
    assert!(!first_partial.exists(), "no partial was started");
}

/// A file of 9 MiB, from a server of its own: long enough for one report on its way.
fn long_file() -> (TestServer, [RemoteFile; 1]) {
    let body: &'static [u8] = vec![1u8; 9 << 20].leak();
    let server = TestServer::replying(vec![("200 OK", body)]);
    let file = RemoteFile { path: "m.gguf".into(), url: server.url.clone(), size: Some(9 << 20), sha256: None };
    (server, [file])
}

#[test]
fn regression_a_watched_pull_reports_the_bytes_as_they_arrive() {
    // regression: a pull told of a file only once it was whole, so one of 20 GiB stood still.
    let store = tempfile::tempdir().unwrap();
    let (_server, files) = long_file();
    let mut told = Vec::new();
    pull_into_watching(store.path(), &spec(), &files, &Cancel::new(), |progress| {
        told.push(match progress {
            Progress::Received { held, .. } => Some(held),
            Progress::Confirmed { .. } => None,
        });
    })
    .unwrap();
    let [Some(held), None] = told[..] else { panic!("{told:?}") };
    assert!((8 << 20..9 << 20).contains(&held), "{held}");
}

#[test]
fn a_pull_cancelled_while_it_reports_keeps_exactly_what_it_reported() {
    let store = tempfile::tempdir().unwrap();
    let (_server, files) = long_file();
    let cancel = Cancel::new();
    let mut last = 0;
    let outcome = pull_into_watching(store.path(), &spec(), &files, &cancel, |progress| {
        if let Progress::Received { held, .. } = progress {
            last = held;
            cancel.cancel();
        }
    });
    let err = outcome.unwrap_err();
    assert!(matches!(StoreError::in_chain(&err), Some(StoreError::Cancelled(_))), "{err:?}");
    let dest = dest_path(store.path(), &spec(), "m.gguf");
    assert!(!dest.exists());
    assert_eq!(partial_path(&files[0], &dest).metadata().unwrap().len(), last);
}

#[test]
fn regression_a_pull_the_disk_has_no_room_for_asks_for_nothing() {
    let huge = |path: &str| RemoteFile { path: path.into(), url: "http://127.0.0.1:1/never-asked".into(), size: Some(1 << 60), sha256: None };
    for files in [vec![huge("m.gguf")], vec![huge(FIRST), huge(SECOND)]] {
        let store = tempfile::tempdir().unwrap();
        if bf_home::free_disk_space(store.path()).is_err() {
            // Nothing to refuse it by: the decision itself is tested in `space`.
            return;
        }
        let err = pull_into(store.path(), &spec(), &files).unwrap_err();
        assert!(matches!(StoreError::in_chain(&err), Some(StoreError::NoRoom(_))), "{err:?}");
        assert!(!partial_path(&files[0], &dest_path(store.path(), &spec(), &files[0].path)).exists());
    }
}

/// A file the Hub lists at `path`, `body` to be had at `url`.
fn file_at(path: &str, url: &str, body: &[u8]) -> RemoteFile {
    RemoteFile { path: path.into(), url: url.into(), size: Some(body.len() as u64), sha256: None }
}

fn of_quant(quant: &str) -> ModelSpec {
    ModelSpec { repo: "org/m".into(), quant: Some(quant.into()) }
}

#[test]
fn regression_two_quants_that_only_their_folders_tell_apart_are_two_models() {
    // regression: both were `model.gguf` in the store: the second replaced the first, and
    // neither was found by the name it was pulled by.
    let store = tempfile::tempdir().unwrap();
    for (quant, body) in [("Q4", &b"GGUF4"[..]), ("Q8", &b"GGUF8"[..])] {
        let server = TestServer::replying(vec![("200 OK", body)]);
        let file = file_at(&format!("{quant}/model.gguf"), &server.url, body);
        pull_into(store.path(), &of_quant(quant), &[file]).unwrap();
    }
    for (quant, body) in [("Q4", b"GGUF4"), ("Q8", b"GGUF8")] {
        let name = format!("org/m:{quant}");
        let found = scan_store(store.path()).unwrap().resolve_in_store(store.path(), &name).unwrap();
        assert_eq!(fs::read(&found.path).unwrap(), body);
        remove_from_store(store.path(), &name).unwrap();
        assert!(!found.path.exists());
    }
    assert_eq!(listed(store.path()), (vec![], 0));
}

#[test]
fn a_file_keeps_its_folder_only_for_a_quant_its_name_does_not_say() {
    let place = |path: &str, spec: &ModelSpec| place_of(&file_at(path, "", b""), spec);
    assert_eq!(place("gguf/Q4_K_M/model.gguf", &of_quant("q4_k_m")).unwrap(), Path::new("gguf/Q4_K_M/model.gguf"));
    for (path, flat, spec) in [
        ("Q4/m-Q4.gguf", "m-Q4.gguf", of_quant("Q4")),
        ("Q4/model.gguf", "model.gguf", spec()),
        ("BF16/model.gguf", "model.gguf", of_quant("F16")),
    ] {
        assert_eq!(place(path, &spec).unwrap(), Path::new(flat), "{path}");
    }
    for hostile in ["../Q4/model.gguf", "Q4/../../model.gguf", "/Q4/model.gguf", "C:/Q4/model.gguf", "..\\x/Q4/model.gguf", "Q4//model.gguf"] {
        let err = place(hostile, &of_quant("Q4")).unwrap_err();
        assert!(matches!(StoreError::in_chain(&err), Some(StoreError::Upstream(_))), "{hostile}: {err:?}");
    }
}
