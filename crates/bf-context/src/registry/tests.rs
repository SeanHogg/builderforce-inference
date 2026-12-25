use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};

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
