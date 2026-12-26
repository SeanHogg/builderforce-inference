use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};

/// A registry with an open workspace for each name, in canonical spelling, and its folder.
fn opened(names: &[&str]) -> (tempfile::TempDir, Arc<Registry>, Vec<PathBuf>) {
    let dir = tempfile::tempdir().unwrap();
    let registry = Registry::new(dir.path().join("data"));
    let roots = names.iter().map(|name| folder(&dir, name)).collect::<Vec<_>>();
    roots.iter().for_each(|root| drop(registry.ensure(root).unwrap()));
    (dir, registry, roots)
}

fn folder(dir: &tempfile::TempDir, name: &str) -> PathBuf {
    std::fs::create_dir(dir.path().join(name)).unwrap();
    paths::canonical_root(&dir.path().join(name)).unwrap()
}

#[test]
fn regression_a_workspace_added_again_is_no_longer_to_be_deleted() {
    // regression: it stayed on that list, and a round after its next removal from the other
    // list, by whomever, could delete the file under the open index.
    let (dir, _, roots) = opened(&["a"]);
    let registry = Registry::new(dir.path().join("data"));
    registry.leftovers.add(&roots[0]);
    registry.ensure(&roots[0]).unwrap();
    assert!(registry.leftovers.roots().is_empty());
}

#[test]
fn regression_a_damaged_list_is_kept_aside_and_the_new_one_has_every_open_workspace() {
    // regression: nothing was saved any more until somebody repaired the list.
    let (dir, registry, mut roots) = opened(&["a", "b"]);
    let data = dir.path().join("data");
    std::fs::write(data.join("workspaces.json"), "[\"/x\", ").unwrap();
    roots.push(folder(&dir, "c"));
    registry.ensure(&roots[2]).unwrap();
    assert_eq!(registry.saved.read().unwrap(), roots);
    let files = std::fs::read_dir(&data).unwrap().map(|f| f.unwrap().path());
    let aside: Vec<_> = files.filter(|f| f.to_string_lossy().contains("workspaces.damaged-")).collect();
    assert_eq!(aside.len(), 1);
    assert_eq!(std::fs::read_to_string(&aside[0]).unwrap(), "[\"/x\", ");
}

#[test]
fn a_failed_opening_takes_off_the_list_only_what_it_put_there() {
    // What another process had listed before stays, and is resumed.
    let (dir, registry, _) = opened(&[]);
    let roots = ["listed", "new"].map(|name| folder(&dir, name));
    registry.saved.add(&roots[0]).unwrap();
    for root in &roots {
        std::fs::create_dir_all(paths::index_db(&registry.data_dir, root)).unwrap();
        assert!(registry.ensure(root).is_err());
    }
    assert_eq!(registry.saved.read().unwrap(), roots[..1]);
}

#[test]
fn regression_a_list_that_is_gone_starts_again_with_every_open_workspace() {
    // regression: it started with the one that was added next.
    let (dir, registry, mut roots) = opened(&["a", "b"]);
    std::fs::remove_file(dir.path().join("data/workspaces.json")).unwrap();
    roots.push(folder(&dir, "c"));
    registry.ensure(&roots[2]).unwrap();
    assert_eq!(registry.saved.read().unwrap(), roots);
    roots.iter().for_each(|root| assert!(registry.remove(root).unwrap()));
    assert!(registry.saved.read().unwrap().is_empty(), "a list that a user has emptied stays empty");
}

#[test]
fn regression_a_round_lists_the_workspaces_that_could_not_be_listed_before() {
    // regression: they stayed off the list for as long as the service ran.
    let (dir, registry, _) = opened(&[]);
    let roots = ["a", "b"].map(|name| folder(&dir, name));
    // A folder in its place, which cannot be read or replaced.
    let list = dir.path().join("data/workspaces.json");
    std::fs::create_dir_all(&list).unwrap();
    roots.iter().for_each(|root| drop(registry.ensure(root).unwrap()));
    registry.list_again();
    std::fs::remove_dir(&list).unwrap();
    registry.workspaces.lock().unwrap().remove(&roots[0]);
    registry.list_again();
    assert_eq!(registry.saved.read().unwrap(), roots[1..], "the one that is still open");
    assert!(registry.unlisted.lock().unwrap().is_empty());
}

#[test]
fn regression_an_old_note_does_not_undo_a_removal_by_another_process() {
    // regression: a workspace that could not be listed once was listed again by every later
    // round in which it was open, also after another process had removed it.
    let (dir, registry, roots) = opened(&["a", "b"]);
    let note = |root: &PathBuf| registry.unlisted.lock().unwrap().push(root.clone());
    note(&roots[0]);
    assert!(registry.remove(&roots[0]).unwrap());
    assert!(registry.unlisted.lock().unwrap().is_empty(), "removed here");
    note(&roots[0]);
    registry.ensure(&roots[0]).unwrap();
    let other = Registry::new(dir.path().join("data"));
    assert!(other.saved.remove(&roots[0]).unwrap());
    registry.list_again();
    assert_eq!(registry.saved.read().unwrap(), roots[1..], "listed here, and then removed there");
}

#[test]
fn regression_opening_many_workspaces_waits_for_a_damaged_list_no_more_often_than_opening_one() {
    // regression: the start of the service waited twice for each of them.
    let waits = |names: &[&str]| {
        let (dir, _, roots) = opened(names);
        std::fs::write(dir.path().join("data/removed-workspaces.json"), "no list").unwrap();
        let registry = Registry::new(dir.path().join("data"));
        registry.delete_closed();
        roots.iter().for_each(|root| drop(registry.ensure(root).unwrap()));
        assert_eq!(registry.statuses().len(), names.len());
        [&registry.saved, &registry.leftovers.list].map(|list| list.waits.load(Ordering::SeqCst))
    };
    assert_eq!(waits(&["a"]), waits(&["a", "b", "c", "d"]));
}

#[test]
fn regression_the_health_is_told_while_the_saved_list_is_locked() {
    // regression: it waited for the workspaces, and they for the process that had the lock.
    let (dir, registry, _) = opened(&["a"]);
    let new = folder(&dir, "b");
    let list = std::fs::File::options().write(true).open(dir.path().join("data/workspaces.lock")).unwrap();
    list.lock().unwrap();
    std::thread::scope(|s| {
        let adding = s.spawn(|| registry.ensure(&new).map(drop));
        while registry.workspaces.try_lock().is_ok() {
            assert!(!adding.is_finished(), "it did not wait for the list");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(registry.health().workspaces, 1);
        assert!(registry.workspaces.try_lock().is_err(), "it was told only after the wait");
        drop(list);
        adding.join().unwrap().unwrap();
    });
    assert_eq!(registry.health().workspaces, 2);
}

/// The drive is not there, so nothing but the lists says how it was spelled.
#[cfg(windows)]
#[test]
fn regression_a_drive_letter_in_the_other_case_finds_the_index() {
    // regression: the workspace went off the list, "removed" was told, and the file stayed.
    let (dir, registry, _) = opened(&[]);
    let drive = ('D'..='Z').rev().find(|d| !Path::new(&format!("{d}:\\")).exists()).unwrap();
    let [upper, lower] = [drive, drive.to_ascii_lowercase()].map(|d| PathBuf::from(format!("{d}:\\gone\\code")));
    let db = paths::index_db(&registry.data_dir, &upper);
    drop(Index::open(dir.path(), &db, None).unwrap());
    registry.saved.add(&upper).unwrap();
    assert!(registry.remove(&lower).unwrap());
    assert!(!db.exists() && registry.saved.read().unwrap().is_empty());
}

/// A model whose file is not there until it is.
struct Late(Arc<AtomicBool>);

impl Embedder for Late {
    fn fingerprint(&self) -> String {
        "late".into()
    }
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if !self.0.load(Ordering::SeqCst) {
            return Err(anyhow!("no model file"));
        }
        Ok(vec![vec![1.0; 4]; texts.len()])
    }
}

#[test]
fn regression_a_round_tries_again_to_embed() {
    // regression: after a failure the next try waited for the next change of a file.
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.ts"), "export function alpha() {}\n").unwrap();
    let there = Arc::new(AtomicBool::new(false));
    let db = dir.path().join("index.db");
    let index = Index::open(dir.path(), &db, Some(Arc::new(Late(there.clone())))).unwrap();
    round(&index);
    assert!(matches!(index.status().phase, Phase::Scanning { .. }), "the scan is left alone");

    index.scan().unwrap();
    index.embed_or_report();
    assert_eq!((index.status().embedded, index.status().phase), (0, Phase::Ready));
    there.store(true, Ordering::SeqCst);
    round(&index);
    assert_eq!(index.status().embedded, 1);
}

/// A model that says when its first call starts, ends that call when told to, and keeps
/// the texts of every call.
struct Slow {
    started: Sender<()>,
    go_on: Mutex<Receiver<()>>,
    seen: Arc<Mutex<Vec<String>>>,
}

impl Embedder for Slow {
    fn fingerprint(&self) -> String {
        "slow".into()
    }
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let first = {
            let mut seen = self.seen.lock().unwrap();
            seen.extend_from_slice(texts);
            seen.len() == texts.len()
        };
        if first {
            self.started.send(())?;
            self.go_on.lock().unwrap().recv()?;
        }
        Ok(vec![vec![1.0; 4]; texts.len()])
    }
}

/// An index at `db` of `files` files, not embedded yet, whose model is [`Slow`]; the texts it
/// was given, and what says that it has started and tells it to go on.
pub(super) fn slow_index(dir: &Path, db: &Path, files: usize) -> (Index, Arc<Mutex<Vec<String>>>, Receiver<()>, Sender<()>) {
    (0..files).for_each(|i| write(dir, &format!("name{i}")));
    let (started, has_started) = channel();
    let (go, go_on) = channel();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let slow = Slow { started, go_on: Mutex::new(go_on), seen: seen.clone() };
    let index = Index::open(dir, db, Some(Arc::new(slow))).unwrap();
    index.scan().unwrap();
    (index, seen, has_started, go)
}

pub(super) fn write(dir: &Path, name: &str) {
    std::fs::write(dir.join(format!("{name}.ts")), format!("export function {name}() {{}}\n")).unwrap();
}

#[test]
fn regression_a_call_that_waits_returns_when_everything_is_embedded() {
    // regression: `bf-context index` was over, with exit code 0, while the thread that
    // embeds had only begun.
    let dir = tempfile::tempdir().unwrap();
    let (index, seen, has_started, go) = slow_index(dir.path(), &dir.path().join("index.db"), 2);
    let status = std::thread::scope(|s| {
        s.spawn(|| index.embed_or_report());
        has_started.recv().unwrap();
        let command = s.spawn(|| index.embed_and_wait().map(|_| index.status()));
        // Time to come back too early, if it does.
        std::thread::sleep(Duration::from_millis(100));
        go.send(()).unwrap();
        command.join().unwrap().unwrap()
    });
    assert_eq!((status.embedded, status.chunks, status.phase), (2, 2, Phase::Ready));
    assert_eq!(seen.lock().unwrap().len(), 2, "each text once");
}

#[test]
fn a_call_that_waits_gives_the_error_to_its_caller() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "alpha");
    let late = Late(Arc::new(AtomicBool::new(false)));
    let index = Index::open(dir.path(), &dir.path().join("index.db"), Some(Arc::new(late))).unwrap();
    index.scan().unwrap();
    assert!(index.embed_and_wait().unwrap_err().to_string().contains("no model file"));
    assert_eq!(index.status().phase, Phase::Ready, "it is searched by keywords");
}

#[test]
fn regression_a_round_and_a_change_beside_a_first_embedding_embed_nothing_twice() {
    // regression: each of them embedded the batch that was not stored yet once more.
    let dir = tempfile::tempdir().unwrap();
    let (index, seen, has_started, go) = slow_index(dir.path(), &dir.path().join("index.db"), 2);
    let meanwhile = std::thread::scope(|s| {
        s.spawn(|| index.embed_or_report());
        has_started.recv().unwrap();
        round(&index);
        write(dir.path(), "gamma");
        index.follow(&[dir.path().join("gamma.ts")]);
        let status = index.status();
        go.send(()).unwrap();
        status
    });
    let mut texts = seen.lock().unwrap().clone();
    let calls = texts.len();
    texts.sort();
    texts.dedup();
    assert_eq!((calls, texts.len()), (3, 3), "each text once: {texts:?}");
    assert_eq!((meanwhile.embedded, meanwhile.phase), (0, Phase::Embedding));
    assert_eq!((index.status().embedded, index.status().phase), (3, Phase::Ready));
}
