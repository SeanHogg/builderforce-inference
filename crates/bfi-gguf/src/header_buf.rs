//! The ONE rule for parsing a GGUF header that arrives in pieces ([`HeaderBuf`]), for a
//! reader ([`ModelHeader::from_reader`]) and a push stream ([`crate::TensorStream`]) alike.

use crate::error::{GgufError, Result};
use crate::header::ModelHeader;

/// The longest header read: past it a file is refused, never read into memory whole while
/// a corrupt length keeps asking for more. The largest vocabularies make headers of tens
/// of MB; a browser tab has less to spare.
pub(crate) const MAX_HEADER_BYTES: usize = if cfg!(target_arch = "wasm32") { 64 << 20 } else { 128 << 20 };
/// The smallest growth between two parse attempts.
const MIN_GROWTH: usize = if cfg!(test) { 16 } else { 32 * 1024 };
/// How many times larger than the last attempt the next one is. The failed attempts then
/// sum to under 4/3 of the header, and at most 4 headers' worth of bytes are held.
const GROWTH: usize = 4;

/// Header bytes as they arrive, parsed again only once the buffer is [`GROWTH`] times what
/// the last attempt saw. Each attempt starts from byte 0, so parsing every chunk (or every
/// fixed step) is quadratic in the header, and a 150k-token vocabulary makes one of 5 MB
/// and more; growing by a factor keeps all the attempts within a small multiple of it.
pub(crate) struct HeaderBuf {
    bytes: Vec<u8>,
    /// How much of `bytes` the last attempt saw.
    tried: usize,
    /// [`MAX_HEADER_BYTES`] (a test sets a small one).
    limit: usize,
    /// Bytes given to the parser, over all attempts.
    #[cfg(test)]
    pub(crate) parsed: usize,
}

impl Default for HeaderBuf {
    fn default() -> Self {
        Self::with_limit(MAX_HEADER_BYTES)
    }
}

impl HeaderBuf {
    pub(crate) fn with_limit(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            tried: 0,
            limit,
            #[cfg(test)]
            parsed: 0,
        }
    }

    /// Bytes held.
    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Everything held, given up to the caller (a stream's first tensor bytes may follow
    /// the header).
    pub(crate) fn take(&mut self) -> Vec<u8> {
        self.tried = 0;
        std::mem::take(&mut self.bytes)
    }

    /// Add `chunk`: the header once an attempt parses it, `None` when more is needed.
    pub(crate) fn push(&mut self, chunk: &[u8]) -> Result<Option<ModelHeader>> {
        let next = (self.tried * GROWTH).max(self.tried + MIN_GROWTH).min(self.limit);
        // Room for the next attempt and no more: left to double, the buffer would end up
        // with twice what it may hold, and be copied at each doubling.
        let held = self.bytes.len() + chunk.len();
        if held > self.bytes.capacity() {
            self.bytes.reserve_exact(held.max(next) - self.bytes.len());
        }
        self.bytes.extend_from_slice(chunk);
        if self.tried > 0 && self.bytes.len() < next {
            return Ok(None);
        }
        self.flush()
    }

    /// Parse what is held, under the next attempt's size too (the source ended). Bytes an
    /// attempt already saw are not parsed again, and none past the limit are parsed: a
    /// header that does not end within it is [`GgufError::HeaderTooLarge`].
    pub(crate) fn flush(&mut self) -> Result<Option<ModelHeader>> {
        let seen = self.bytes.len().min(self.limit);
        if seen == self.tried {
            return Ok(None);
        }
        self.tried = seen;
        #[cfg(test)]
        {
            self.parsed += seen;
        }
        match ModelHeader::from_bytes(&self.bytes[..seen]) {
            Ok(header) => Ok(Some(header)),
            Err(GgufError::Truncated) if seen == self.limit => Err(GgufError::HeaderTooLarge { limit: self.limit }),
            Err(GgufError::Truncated) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::write_gguf;
    use crate::MetaValue;
    use std::collections::BTreeMap;
    use std::io::Read;

    /// A tensorless GGUF whose header is a vocabulary of `tokens` tokens.
    fn vocab(tokens: usize) -> Vec<u8> {
        let list = (0..tokens).map(|i| MetaValue::String(format!("token{i}"))).collect();
        write_gguf(&BTreeMap::from([("tokenizer.ggml.tokens".to_string(), MetaValue::Array(list))]), &[]).unwrap()
    }

    #[test]
    fn regression_a_header_in_chunks_is_parsed_in_linear_not_quadratic_bytes() {
        // regression: `from_reader` parsed the whole buffer again after every 32 KiB, and
        // `TensorStream` after every 256 KiB: a 5 MB header cost hundreds of MB of parsing.
        let bytes = vocab(20_000);
        let whole = ModelHeader::from_bytes(&bytes).unwrap();
        for chunk in [100, 1000, 4096] {
            let mut buf = HeaderBuf::default();
            let mut header = None;
            for c in bytes.chunks(chunk) {
                header = buf.push(c).unwrap();
                if header.is_some() {
                    break;
                }
            }
            let header = header.or_else(|| buf.flush().unwrap()).expect("the whole header arrived");
            assert_eq!(header.metadata, whole.metadata, "chunk {chunk}");
            // Failed attempts sum to under 4/3 of the header; the last one reads it whole.
            // (Parsed again at every chunk, it was over 30 headers' worth at 4096.)
            assert!(buf.parsed * 3 <= 7 * bytes.len(), "chunk {chunk}: parsed {} for a {}-byte header", buf.parsed, bytes.len());
        }
    }

    #[test]
    fn a_ten_times_larger_header_costs_ten_times_the_parsing_and_the_buffer() {
        const CHUNK: usize = 512;
        for tokens in [1_000, 10_000, 100_000] {
            let mut file = vocab(tokens);
            let header = file.len();
            file.resize(header * 10, 0); // the weights, which are never held to parse it
            let (mut buf, mut peak) = (HeaderBuf::default(), 0);
            for chunk in file.chunks(CHUNK) {
                let done = buf.push(chunk).unwrap().is_some();
                peak = peak.max(buf.bytes.capacity());
                if done {
                    break;
                }
            }
            assert!(buf.parsed <= 6 * header, "{tokens} tokens: {} bytes parsed for {header}", buf.parsed);
            assert!(peak <= GROWTH * header + CHUNK, "{tokens} tokens: {peak} bytes held for {header}");
        }
    }

    #[test]
    fn a_flush_never_parses_the_same_bytes_twice_and_an_error_is_not_swallowed() {
        let bytes = vocab(10);
        let mut buf = HeaderBuf::default();
        assert!(buf.push(&bytes[..40]).unwrap().is_none());
        assert_eq!(buf.parsed, 40);
        assert!(buf.flush().unwrap().is_none());
        assert_eq!(buf.parsed, 40, "nothing new to parse");
        assert!(matches!(HeaderBuf::default().push(b"XXXXXXXX"), Err(GgufError::BadMagic)));
    }

    /// The start of a GGUF whose first metadata key claims to be `len` bytes long.
    fn hostile(len: u64) -> Vec<u8> {
        let mut head = b"GGUF".to_vec();
        head.extend(3u32.to_le_bytes());
        head.extend([0u64, 1, len].map(u64::to_le_bytes).concat());
        head
    }

    #[test]
    fn regression_a_header_that_never_ends_is_refused_at_the_limit() {
        // regression: every attempt was "truncated", so the whole file was read into memory.
        struct Counted<R>(R, usize);
        impl<R: Read> Read for Counted<R> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let n = self.0.read(buf)?;
                self.1 += n;
                Ok(n)
            }
        }
        let head = hostile(1 << 40);
        let mut endless = Counted(head.as_slice().chain(std::io::repeat(0)), 0);
        let err = ModelHeader::from_reader(&mut endless).unwrap_err();
        assert!(matches!(err, GgufError::HeaderTooLarge { limit: MAX_HEADER_BYTES }), "{err}");
        assert!(endless.1 <= MAX_HEADER_BYTES + 32 * 1024, "read {} bytes", endless.1);
    }

    #[test]
    fn the_limit_is_tried_before_it_is_an_error_and_does_not_count_what_follows_the_header() {
        let bytes = vocab(100);
        // The next attempt would be far past the limit: it is made at the limit instead.
        let mut buf = HeaderBuf::with_limit(bytes.len());
        assert!(buf.push(&bytes[..bytes.len() / 2]).unwrap().is_none());
        assert!(buf.push(&bytes[bytes.len() / 2..]).unwrap().is_some(), "a header of exactly the limit");
        let mut short = HeaderBuf::with_limit(bytes.len() / 2);
        assert!(matches!(short.push(&bytes), Err(GgufError::HeaderTooLarge { .. })));
        // One push of a whole file: a small header, then tensor bytes past the limit.
        let mut file = bytes.clone();
        file.resize(bytes.len() * 10, 0);
        let mut buf = HeaderBuf::with_limit(bytes.len());
        assert!(buf.push(&file).unwrap().is_some());
        assert_eq!(buf.take().len(), file.len(), "and none of them is lost");
    }
}
