//! A request to the Hub: every one is made here, so each has the same headers and the same
//! patience with a Hub that says nothing.

use std::time::Duration;

use crate::StoreError;

const UA: &str = concat!("bfi/", env!("CARGO_PKG_VERSION"));

/// How long the Hub may send nothing.
const SILENCE: Duration = Duration::from_secs(60);

pub fn hf_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
        .filter(|s| !s.is_empty())
}

/// GET `url`, with the Hub token when there is one.
pub(super) fn hub_get(url: &str) -> ureq::Request {
    hub_get_within(url, silence())
}

/// [`hub_get`] that fails once the server takes longer than `silence` to connect, or sends
/// nothing for that long. There is no limit to the whole: a download that makes progress is
/// never cut, however slow, and a stalled one ends (a server's pull answers 502 and frees
/// its write slot).
fn hub_get_within(url: &str, silence: Duration) -> ureq::Request {
    let agent = ureq::AgentBuilder::new().timeout_connect(silence).timeout_read(silence).build();
    let req = agent.get(url).set("User-Agent", UA);
    match hf_token() {
        Some(token) => req.set("Authorization", &format!("Bearer {token}")),
        None => req,
    }
}

/// [`SILENCE`], or what `BFI_HF_TIMEOUT_MS` (positive milliseconds) says, for tuning and tests.
fn silence() -> Duration {
    std::env::var("BFI_HF_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .map_or(SILENCE, Duration::from_millis)
}

/// A request that failed with `e`, as the message `said`: what the Hub does not have is not
/// found, and anything else its failure.
pub(super) fn request_failed(e: &ureq::Error, said: String) -> StoreError {
    match e {
        ureq::Error::Status(404, _) => StoreError::NotFound(said),
        _ => StoreError::Upstream(said),
    }
}

pub(super) fn hf_err(repo: &str, e: ureq::Error) -> StoreError {
    let said = match &e {
        ureq::Error::Status(status @ (401 | 403), _) => {
            // The Hub says 401 of a repo that is not there, too.
            format!("Hugging Face denied {repo} (HTTP {status}): no such repo, or it is private or gated; check the name, or set HF_TOKEN")
        }
        ureq::Error::Status(status, _) => format!("Hugging Face HTTP {status} for {repo}"),
        e => format!("Hugging Face request for {repo}: {e}"),
    };
    request_failed(&e, said)
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    use super::*;

    /// A server that promises 8 bytes and sends one every `pause`; with none, never any.
    fn slow_server(pause: Option<Duration>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/m.gguf", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let asked = BufReader::new(stream.try_clone().unwrap()).lines().map(Result::unwrap);
            asked.take_while(|line| !line.is_empty()).for_each(drop);
            stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\n").unwrap();
            let Some(pause) = pause else {
                // Open, and silent, until the client gives up.
                let _ = stream.read(&mut [0]);
                return;
            };
            for byte in b"GGUFbody" {
                std::thread::sleep(pause);
                stream.write_all(&[*byte]).unwrap();
            }
        });
        url
    }

    fn body(url: &str, silence: Duration) -> anyhow::Result<Vec<u8>> {
        let mut body = Vec::new();
        hub_get_within(url, silence).call()?.into_reader().read_to_end(&mut body)?;
        Ok(body)
    }

    #[test]
    fn regression_only_silence_ends_a_download_never_how_long_it_takes() {
        // regression: one deadline of an hour covered the whole body, so a large model on a
        // slow link was cut while it was still arriving, and a dead one was held for the hour.
        let slow = slow_server(Some(Duration::from_millis(300)));
        assert_eq!(body(&slow, Duration::from_secs(2)).unwrap(), b"GGUFbody", "2.4 s in all");
        assert!(body(&slow_server(None), Duration::from_secs(1)).is_err());
    }

    #[test]
    fn regression_what_the_hub_does_not_have_is_not_found() {
        // regression: a repo or file that is not there was the Hub's failure, a 502.
        let error = |status| hf_err("org/m", ureq::Error::Status(status, ureq::Response::new(status, "X", "").unwrap()));
        assert_eq!(error(404), StoreError::NotFound("Hugging Face HTTP 404 for org/m".into()));
        assert_eq!(error(500), StoreError::Upstream("Hugging Face HTTP 500 for org/m".into()));
    }

    #[test]
    fn regression_a_denied_repo_may_be_a_mistyped_one() {
        // regression: the message spoke of gated repos alone.
        for status in [401, 403] {
            let error = hf_err("org/m", ureq::Error::Status(status, ureq::Response::new(status, "X", "").unwrap()));
            let said = format!("Hugging Face denied org/m (HTTP {status}): no such repo, or it is private or gated; check the name, or set HF_TOKEN");
            assert_eq!(error, StoreError::Upstream(said));
        }
    }
}
