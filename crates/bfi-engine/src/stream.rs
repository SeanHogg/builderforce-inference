//! A host's GGUF byte chunks → whole tensors, handed to a backend's [`TensorSink`] as
//! [`TensorStream`] completes them. Each chunk is pushed and dropped; peak host memory is
//! the header plus the tensor being assembled — never the whole file.

use bfi_gguf::{ModelHeader, StreamedTensor, TensorStream};

use crate::errors::{error, gguf, EngineError, Kind};

/// Where the GGUF bytes come from: a browser `ReadableStream`, chunks a Node host pushes
/// from a file, … Owned by the glue crate.
#[allow(async_fn_in_trait)]
pub trait ByteSource {
    /// The next chunk, or `None` at the end of the file.
    async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError>;
}

/// Where a backend puts streamed tensors.
#[allow(async_fn_in_trait)]
pub trait TensorSink {
    /// Called once the header is known, then for every chunk after; `done` is the
    /// tensors that chunk completed (often none). Only the first call has metadata.
    /// Initialize the loader and tokenizer then, even if there are no tensors yet.
    async fn accept(&mut self, header: &ModelHeader, done: Vec<StreamedTensor>) -> Result<(), EngineError>;
}

/// Drain `source` into `sink`, reporting `(loaded, total)` bytes after each chunk.
pub async fn pump(
    source: &mut impl ByteSource,
    total_bytes: f64,
    on_progress: &mut dyn FnMut(f64, f64),
    sink: &mut impl TensorSink,
) -> Result<(), EngineError> {
    let mut stream = TensorStream::new();
    let mut loaded = 0f64;
    while let Some(bytes) = source.next_chunk().await? {
        loaded += bytes.len() as f64;
        let done = stream.push(&bytes).map_err(gguf)?;
        drop(bytes);
        if let Some(header) = stream.header() {
            sink.accept(header, done).await?;
            // CPU and GPU now own their configuration and tokenizer, and auto has
            // chosen its backend. Keep only the tensor directory for later chunks.
            if !header.metadata.is_empty() {
                stream.discard_metadata();
            }
        }
        on_progress(loaded, total_bytes);
    }
    let tail = stream.flush_header().map_err(gguf)?;
    let header = stream
        .header()
        .ok_or_else(|| error(Kind::LoadFailed, "empty GGUF stream"))?;
    sink.accept(header, tail).await?;
    stream.finish().map_err(|_| {
        error(
            Kind::LoadFailed,
            format!("stream ended before every tensor arrived ({loaded} of {total_bytes} bytes)"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::block_on;
    use bfi_gguf::writer::{write_gguf, TensorWrite};
    use bfi_gguf::{lookup_type, MetaValue, TYPE_F32};
    use std::collections::BTreeMap;

    struct Chunks(std::vec::IntoIter<Vec<u8>>);

    impl ByteSource for Chunks {
        async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
            Ok(self.0.next())
        }
    }

    #[derive(Default)]
    struct Probe {
        calls: usize,
        tensors: Vec<StreamedTensor>,
    }

    impl TensorSink for Probe {
        async fn accept(&mut self, header: &ModelHeader, done: Vec<StreamedTensor>) -> Result<(), EngineError> {
            if self.calls == 0 {
                assert!(header.get("tokenizer.ggml.tokens").is_some());
                assert!(done.is_empty());
            } else {
                assert!(header.metadata.is_empty(), "metadata still live on call {}", self.calls);
            }
            self.calls += 1;
            self.tensors.extend(done);
            Ok(())
        }
    }

    #[test]
    fn regression_the_pump_releases_vocabulary_before_the_first_weight_arrives() {
        let tokens = MetaValue::Array(vec![MetaValue::String("token".into()); 1024]);
        let meta = BTreeMap::from([("tokenizer.ggml.tokens".into(), tokens)]);
        let weight = TensorWrite {
            name: "a".into(),
            dims: vec![2],
            ty: lookup_type(TYPE_F32).unwrap(),
            data: vec![7; 8],
        };
        let file = write_gguf(&meta, &[weight]).unwrap();
        let at = ModelHeader::from_bytes(&file).unwrap().tensor_data_offset as usize;
        for n in [7, 8] {
            let mut source = Chunks(vec![file[..at].to_vec(), file[at..at + 4].to_vec(), file[at + 4..at + n].to_vec()].into_iter());
            let mut sink = Probe::default();
            let result = block_on(pump(&mut source, file.len() as f64, &mut |_, _| {}, &mut sink));
            assert_eq!(sink.calls, 4); // header, two chunks, final flush
            if n == 8 {
                result.unwrap();
                assert_eq!(sink.tensors.len(), 1);
                assert_eq!(sink.tensors[0].bytes, [7; 8]);
            } else {
                assert_eq!(result.unwrap_err().kind, Kind::LoadFailed);
                assert!(sink.tensors.is_empty());
            }
        }
    }
}
