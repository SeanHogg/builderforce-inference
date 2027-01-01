//! A tiny Hugging Face endpoint, the toy model it serves, and a server that may write.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use bfi_gguf::MetaValue;
use bfi_runtime::digest::{digest_reader, DigestAlg};
use serde_json::{json, Value};

use crate::tests::toy_model::{self, byte_level_letters, strings};
use crate::ServerConfig;

/// A file the fixture serves: its repo path, its bytes, and the sha256 the tree entry
/// claims (`None`: the Hub knows none).
pub(super) struct Served {
    pub(super) path: String,
    pub(super) bytes: Vec<u8>,
    pub(super) sha256: Option<String>,
}

impl Served {
    /// `path` with `bytes`, the tree entry carrying their real sha256.
    pub(super) fn honest(path: &str, bytes: Vec<u8>) -> Self {
        let sha256 = digest_reader(&bytes[..], &DigestAlg::Sha256).unwrap().0;
        Self { path: path.into(), bytes, sha256: Some(sha256) }
    }
}

/// A tiny Hugging Face endpoint: the tree listing of `org/toy` and the bytes of `files`, one request per
/// connection. `gate`, when given, is told when a download's bytes are asked for and waits
/// for the answer before serving them (a pull in flight, for the 409 test). `trickle`, when
/// given, serves a fresh download in two halves — the first, a signal, a wait for the
/// test's word, then the rest — so the test can abandon a pull in flight.
pub(super) struct Fixture {
    pub(super) url: String,
    /// How many downloads asked for a range (a resumed pull), so far.
    ranged: Arc<AtomicUsize>,
}

impl Fixture {
    pub(super) fn ranged(&self) -> usize {
        self.ranged.load(Ordering::Relaxed)
    }
}

/// The two halves of a trickled download: `sent` is told once the first is out, `go`
/// releases the rest.
pub(super) struct Trickle {
    pub(super) sent: mpsc::Sender<()>,
    pub(super) go: mpsc::Receiver<()>,
}

pub(super) fn hf_fixture(files: Vec<Served>, gate: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>) -> Fixture {
    hf_fixture_with(files, gate, None)
}

pub(super) fn hf_fixture_trickling(files: Vec<Served>, trickle: Trickle) -> Fixture {
    hf_fixture_with(files, None, Some(trickle))
}

fn hf_fixture_with(files: Vec<Served>, gate: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>, trickle: Option<Trickle>) -> Fixture {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let ranged = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&ranged);
    std::thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            handle(&files, gate.as_ref(), trickle.as_ref(), &seen, conn);
        }
    });
    Fixture { url, ranged }
}

fn handle(files: &[Served], gate: Option<&(mpsc::Sender<()>, mpsc::Receiver<()>)>, trickle: Option<&Trickle>, ranged: &AtomicUsize, mut conn: TcpStream) {
    let _ = conn.set_read_timeout(Some(Duration::from_secs(10)));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        let n = match conn.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        buf.extend_from_slice(&chunk[..n]);
        if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break at;
        }
        if buf.len() > 64 * 1024 {
            return;
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let target = head.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/");
    let range_from = head
        .lines()
        .find_map(|l| l.to_ascii_lowercase().strip_prefix("range:").map(str::trim).map(str::to_string))
        .and_then(|v| v.strip_prefix("bytes=").map(str::to_string))
        .and_then(|r| r.split('-').next().map(str::to_string))
        .and_then(|n| n.parse::<usize>().ok());
    if range_from.is_some() {
        ranged.fetch_add(1, Ordering::Relaxed);
    }

    // Any other repo is one the Hub does not have: the 404 below.
    if target.starts_with("/api/models/org/toy/tree/") {
        let entries: Vec<Value> = files
            .iter()
            .map(|f| match &f.sha256 {
                Some(sha) => json!({ "type": "file", "path": f.path, "size": f.bytes.len(), "lfs": { "sha256": sha, "size": f.bytes.len() } }),
                None => json!({ "type": "file", "path": f.path, "size": f.bytes.len() }),
            })
            .collect();
        reply(&mut conn, "200 OK", "application/json", serde_json::to_string(&entries).unwrap().as_bytes());
        return;
    }
    let file = target.strip_prefix('/').and_then(|t| t.split("/resolve/main/").nth(1)).and_then(|path| files.iter().find(|f| f.path == path));
    match (file, gate) {
        (Some(f), _) => {
            if let Some((arrived, release)) = gate {
                let _ = arrived.send(());
                let _ = release.recv();
            }
            match range_from.filter(|from| *from > 0) {
                Some(from) => {
                    let body = &f.bytes[from..];
                    let head = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {from}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        f.bytes.len() - 1,
                        f.bytes.len(),
                        body.len()
                    );
                    let _ = conn.write_all(head.as_bytes());
                    let _ = conn.write_all(body);
                }
                None => match trickle {
                    Some(t) => {
                        let half = f.bytes.len() / 2;
                        let _ = conn.set_nodelay(true);
                        let head = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            f.bytes.len()
                        );
                        let _ = conn.write_all(head.as_bytes());
                        let _ = conn.write_all(&f.bytes[..half]);
                        let _ = conn.flush();
                        let _ = t.sent.send(());
                        let _ = t.go.recv();
                        let _ = conn.write_all(&f.bytes[half..]);
                    }
                    None => reply(&mut conn, "200 OK", "application/octet-stream", &f.bytes),
                },
            }
        }
        (None, _) => reply(&mut conn, "404 Not Found", "text/plain", b"no such file"),
    }
}

fn reply(conn: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let head = format!("HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    let _ = conn.write_all(head.as_bytes());
    let _ = conn.write_all(body);
}

/// The toy chat model's GGUF bytes, with an end marker after its byte-level vocabulary.
pub(super) fn toy_gguf() -> Vec<u8> {
    let tokens = [byte_level_letters(), vec!["<|im_end|>".into()]].concat();
    let eos = MetaValue::U32(tokens.len() as u32 - 1);
    toy_model::bytes(&[("model", MetaValue::String("gpt2".into())), ("tokens", strings(tokens)), ("eos_token_id", eos)])
}

/// A config that allows writes against `store` and the endpoint at `url`.
pub(super) fn writes_cfg(store: &Path, url: &str) -> ServerConfig {
    ServerConfig {
        api_key: Some("k".into()),
        allow_model_writes: true,
        models_dir: Some(store.to_path_buf()),
        hf_endpoint: Some(url.into()),
        ..ServerConfig::default()
    }
}

/// The partial files directly in `dir`.
pub(super) fn partials_in(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "partial"))
        .collect();
    found.sort();
    found
}
