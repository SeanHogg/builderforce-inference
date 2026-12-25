//! A server on a local port that gives each request the next reply it was set up with.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::thread::JoinHandle;

/// A reply: its status and headers (`206 X\r\nContent-Range: ...`), then its body. The
/// connection closes behind it.
pub(super) type Reply = (&'static str, &'static [u8]);

pub(super) struct TestServer {
    pub url: String,
    /// The `Range` header of each request, in order.
    requests: JoinHandle<Vec<Option<String>>>,
}

impl TestServer {
    pub(super) fn replying(replies: Vec<Reply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/m.gguf", listener.local_addr().unwrap());
        let requests = std::thread::spawn(move || {
            replies.into_iter().map(|reply| answer(&listener, reply)).collect()
        });
        Self { url, requests }
    }

    /// What was asked, once every reply was given.
    pub(super) fn ranges(self) -> Vec<Option<String>> {
        self.requests.join().unwrap()
    }
}

/// Answer one request: its `Range`.
fn answer(listener: &TcpListener, (head, body): Reply) -> Option<String> {
    let (mut stream, _) = listener.accept().unwrap();
    let lines = BufReader::new(stream.try_clone().unwrap()).lines().map(Result::unwrap);
    let headers: Vec<String> = lines.take_while(|line| !line.is_empty()).collect();
    write!(stream, "HTTP/1.1 {head}\r\nConnection: close\r\n\r\n").unwrap();
    // A client that refuses the reply by its head may already be gone.
    let _ = stream.write_all(body);
    headers.iter().find_map(|h| h.split_once(": ").filter(|(k, _)| k.eq_ignore_ascii_case("range")).map(|(_, v)| v.to_string()))
}
