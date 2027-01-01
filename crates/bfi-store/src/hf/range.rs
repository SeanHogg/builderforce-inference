//! HTTP `Range` reads of a remote file: one range, and a [`Read`] over successive ones, so
//! a GGUF header of any size is read without its weights.

use std::io::{self, Read};

use anyhow::{bail, Context, Result};

use super::request::{hub_get, request_failed};
use crate::StoreError;

/// Refuse a reply to a range from `start` that is not a partial body from there: HTTP 206
/// with a `Content-Range` that starts at `start`.
pub(super) fn check_partial(resp: &ureq::Response, start: u64) -> Result<()> {
    if resp.status() != 206 {
        bail!(StoreError::Upstream(format!("HTTP {} for bytes {start}-, not a partial body", resp.status())));
    }
    let range = resp.header("Content-Range").unwrap_or("(none)");
    let from = range.trim().strip_prefix("bytes ").and_then(|r| r.split_once('-')).and_then(|(from, _)| from.parse().ok());
    if from != Some(start) {
        bail!(StoreError::Upstream(format!("asked for bytes {start}-, the Content-Range is {range}")));
    }
    Ok(())
}

/// How long the file is by a reply that refuses a range of it (HTTP 416), when that says so:
/// `Content-Range: bytes */N`.
pub(super) fn length_past_end(resp: &ureq::Response) -> Option<u64> {
    resp.header("Content-Range")?.trim().strip_prefix("bytes */")?.parse().ok()
}

/// GET `Range: bytes=start-end` (inclusive). Returns body bytes, never more than asked for:
/// a server that ignores the range (HTTP 200) is read only as far as `end`, and refused
/// past the first range, whose bytes it would send again.
fn http_range(url: &str, start: u64, end: u64) -> Result<Vec<u8>> {
    let resp = hub_get(url)
        .set("Range", &format!("bytes={start}-{end}"))
        .call()
        .map_err(|e| request_failed(&e, format!("range GET {url}: {e}")))?;
    if start > 0 || resp.status() == 206 {
        check_partial(&resp, start).with_context(|| format!("range GET {url}"))?;
    }
    let mut buf = Vec::new();
    resp.into_reader()
        .take(end - start + 1)
        .read_to_end(&mut buf)
        .map_err(|e| StoreError::Upstream(format!("read range body: {e}")))?;
    Ok(buf)
}

/// The file at `url` (`size` bytes, when known) read in ranges of `piece` bytes, each
/// fetched only when the bytes before it are used up.
pub(crate) fn ranged_reader(url: &str, size: Option<u64>, piece: usize) -> impl Read + '_ {
    Ranges { fetch: move |start, end| http_range(url, start, end), size, piece, at: 0, held: io::Cursor::new(Vec::new()), ended: false }
}

struct Ranges<F> {
    /// The bytes `start..=end`, fewer at the end of the file.
    fetch: F,
    size: Option<u64>,
    piece: usize,
    /// The next byte to fetch.
    at: u64,
    held: io::Cursor<Vec<u8>>,
    /// A range came back empty, or short in a file of unknown size: the file ends there.
    ended: bool,
}

impl<F: FnMut(u64, u64) -> Result<Vec<u8>>> Read for Ranges<F> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.held.read(buf)?;
        if n > 0 || buf.is_empty() || self.ended || self.size.is_some_and(|size| self.at >= size) {
            return Ok(n);
        }
        let bytes = (self.fetch)(self.at, self.at + self.piece as u64 - 1).map_err(|e| io::Error::other(format!("{e:#}")))?;
        self.at += bytes.len() as u64;
        // A server may send less than was asked: with the size known, the rest is asked for.
        self.ended = bytes.is_empty() || (self.size.is_none() && bytes.len() < self.piece);
        self.held = io::Cursor::new(bytes);
        self.held.read(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_server::{Reply, TestServer};
    use super::*;

    /// Read `data` in pieces of 4: what came out, and the ranges fetched.
    fn read(data: &[u8], size: Option<u64>, limit: usize) -> (Vec<u8>, Vec<(u64, u64)>) {
        let mut asked = Vec::new();
        let mut out = Vec::new();
        let fetch = |start: u64, end: u64| {
            asked.push((start, end));
            Ok(data[start as usize..data.len().min(end as usize + 1)].to_vec())
        };
        let ranges = Ranges { fetch, size, piece: 4, at: 0, held: io::Cursor::new(Vec::new()), ended: false };
        ranges.take(limit as u64).read_to_end(&mut out).unwrap();
        (out, asked)
    }

    #[test]
    fn regression_ranges_are_fetched_only_as_far_as_the_reader_goes() {
        // regression: `bfi fit` fetched one 2 MiB range, so a longer header was "truncated".
        let data = b"0123456789";
        assert_eq!(read(data, Some(10), 5), (b"01234".to_vec(), vec![(0, 3), (4, 7)]), "never past what is read");
        assert_eq!(read(data, Some(10), 99), (data.to_vec(), vec![(0, 3), (4, 7), (8, 11)]));
        assert_eq!(read(data, None, 99).0, data, "a short range ends a file of unknown size");
        // No range starts at the end of the file (HTTP 416).
        assert_eq!(read(&data[..8], Some(8), 99), (data[..8].to_vec(), vec![(0, 3), (4, 7)]));
    }

    /// A file of `size` bytes read in pieces of 4 from a server that gives `replies`: what
    /// came out (or the error), and the ranges asked for.
    fn served(size: Option<u64>, replies: Vec<Reply>) -> (Result<Vec<u8>, String>, Vec<Option<String>>) {
        let server = TestServer::replying(replies);
        let mut out = Vec::new();
        let read = ranged_reader(&server.url, size, 4).read_to_end(&mut out);
        (read.map(|_| out).map_err(|e| e.to_string()), server.ranges())
    }

    #[test]
    fn regression_a_short_range_of_a_known_size_is_not_the_end() {
        // regression: any range shorter than asked ended the file, so its header was "truncated".
        let replies: Vec<Reply> = vec![
            ("206 X\r\nContent-Range: bytes 0-1/6", b"01"),
            ("206 X\r\nContent-Range: bytes 2-5/6", b"2345"),
        ];
        let (read, asked) = served(Some(6), replies);
        assert_eq!(read.unwrap(), b"012345");
        assert_eq!(asked, [Some("bytes=0-3".to_string()), Some("bytes=2-5".to_string())]);
        let (read, _) = served(Some(6), vec![("206 X\r\nContent-Range: bytes 0-1/6", b"01"), ("206 X\r\nContent-Range: bytes 2-2/6", b"")]);
        assert_eq!(read.unwrap(), b"01", "an empty one ends it: never asked for again and again");
    }

    #[test]
    fn regression_a_range_from_another_place_is_refused() {
        let first: Reply = ("206 X\r\nContent-Range: bytes 0-3/8", b"0123");
        for (wrong, why) in [("206 X\r\nContent-Range: bytes 0-3/8", "Content-Range"), ("200 OK", "HTTP 200")] {
            let err = served(Some(8), vec![first, (wrong, b"0123")]).0.unwrap_err();
            assert!(err.contains(why), "{err}");
        }
        assert!(served(Some(8), vec![("206 X\r\nContent-Range: bytes 4-7/8", b"4567")]).0.is_err(), "the first range too");
        // The whole file in reply to the first range is read only as far as asked.
        assert_eq!(served(Some(4), vec![("200 OK", b"01234567")]).0.unwrap(), b"0123");
    }

    #[test]
    fn regression_a_remote_header_that_never_ends_stops_at_the_limit() {
        // regression: each range was read, and held, to the end of the model.
        let mut fetched = 0u64;
        let fetch = |start: u64, end: u64| {
            fetched = end + 1;
            let mut bytes = vec![0u8; (end - start + 1) as usize];
            if start == 0 {
                bytes[..4].copy_from_slice(b"GGUF");
                bytes[4] = 3;
                bytes[16] = 1; // one metadata key,
                bytes[29] = 1; // 2^40 bytes long
            }
            Ok(bytes)
        };
        let piece = bfi_gguf::HEADER_HINT_BYTES;
        let ranges = Ranges { fetch, size: Some(1 << 40), piece, at: 0, held: io::Cursor::new(Vec::new()), ended: false };
        let err = bfi_gguf::ModelHeader::from_reader(ranges).unwrap_err();
        let bfi_gguf::GgufError::HeaderTooLarge { limit } = err else { panic!("{err}") };
        assert!(fetched <= (limit + piece) as u64, "{fetched} bytes for a limit of {limit}");
    }

    #[test]
    fn a_failed_range_is_the_readers_error() {
        let fetch = |_, _| -> Result<Vec<u8>> { bail!("HTTP 500") };
        let mut ranges = Ranges { fetch, size: None, piece: 4, at: 0, held: io::Cursor::new(Vec::new()), ended: false };
        assert_eq!(ranges.read(&mut [0; 4]).unwrap_err().to_string(), "HTTP 500");
    }
}
