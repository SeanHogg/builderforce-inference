//! Push parser: GGUF bytes arrive in arbitrary chunks (a browser
//! `ReadableStream`, an HTTP body) and come out as whole tensors, in file order.
//!
//! Peak memory is the header plus the one tensor being assembled — never the
//! whole file. `BfiEngine` on a GPU hands each finished tensor straight to its
//! GPU buffer and drops the host copy.

use crate::error::{length, refused, GgufError, Result};
use crate::header::{ModelHeader, TensorInfo};
use crate::header_buf::HeaderBuf;

/// One tensor's raw (still packed) bytes, exactly `info.nbytes()` long.
#[derive(Debug)]
pub struct StreamedTensor {
    pub info: TensorInfo,
    pub bytes: Vec<u8>,
}

/// Where a tensor's bytes sit in the file.
#[derive(Clone, Copy)]
struct Placed {
    /// Its index in the header.
    tensor: usize,
    start: u64,
    end: u64,
}

/// Incremental GGUF reader. Feed chunks with [`TensorStream::push`].
#[derive(Default)]
pub struct TensorStream {
    header: Option<ModelHeader>,
    head: HeaderBuf,
    /// The tensors in file order; none starts before the previous one ends.
    order: Vec<Placed>,
    next: usize,
    /// Absolute file position of the next byte `push` will see.
    pos: u64,
    cur: Vec<u8>,
    /// Turns of the placing loop, over all chunks.
    #[cfg(test)]
    pub(crate) steps: usize,
}

impl TensorStream {
    pub fn new() -> Self {
        Self::default()
    }

    /// The header, once enough bytes have arrived to parse it.
    pub fn header(&self) -> Option<&ModelHeader> {
        self.header.as_ref()
    }

    /// Release the parsed metadata (including vocabulary and merges) after the caller
    /// has extracted everything it needs. Subsequent [`Self::header`] calls still expose
    /// tensor descriptors, alignment and offsets, with an empty metadata map. This is
    /// optional and has no effect before a header has been parsed.
    pub fn discard_metadata(&mut self) {
        if let Some(header) = &mut self.header {
            header.metadata.clear();
        }
    }

    /// Bytes consumed so far (header + tensor data + padding).
    pub fn consumed(&self) -> u64 {
        self.pos + self.head.len() as u64
    }

    /// Every tensor in the header has been emitted.
    pub fn is_complete(&self) -> bool {
        self.header.is_some() && self.next >= self.order.len()
    }

    /// Error unless every tensor arrived (call when the source ends).
    pub fn finish(&self) -> Result<()> {
        if self.is_complete() {
            Ok(())
        } else {
            Err(GgufError::Truncated)
        }
    }

    /// Feed the next chunk. Returns the tensors this chunk completed, in file order.
    /// Header errors (bad magic, unknown GGML type naming the tensor) surface from
    /// the call that first parses the complete header: this one, or
    /// [`TensorStream::flush_header`] at end of source.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<StreamedTensor>> {
        let mut done = Vec::new();
        if self.header.is_none() {
            if let Some(header) = self.head.push(chunk)? {
                self.begin(header, &mut done)?;
            }
            return Ok(done);
        }
        self.consume(chunk, &mut done)?;
        Ok(done)
    }

    /// Parse whatever is buffered even if under the next attempt's size (end of source).
    pub fn flush_header(&mut self) -> Result<Vec<StreamedTensor>> {
        let mut done = Vec::new();
        if self.header.is_none() {
            if let Some(header) = self.head.flush()? {
                self.begin(header, &mut done)?;
            }
        }
        Ok(done)
    }

    /// The header is known: place the tensor bytes that arrived behind it.
    fn begin(&mut self, header: ModelHeader, done: &mut Vec<StreamedTensor>) -> Result<()> {
        let held = self.head.take();
        self.start(header)?;
        self.consume(&held, done)
    }

    fn start(&mut self, h: ModelHeader) -> Result<()> {
        // Never left to be noticed by a missing tensor: a model without `output.weight` is
        // taken for one whose output is its token embedding, and answers wrongly.
        let count = h.file_count().map_err(GgufError::Corrupt)?;
        if count > 1 {
            return Err(GgufError::StreamOfPart { count });
        }
        // Every type and place must be known, and sound, before any byte is placed.
        let mut order = Vec::with_capacity(h.tensors.len());
        for (tensor, info) in h.tensors.iter().enumerate() {
            let (start, end) = h.span(info)?;
            order.push(Placed { tensor, start, end });
        }
        order.sort_by_key(|p| (p.start, p.end));
        if let Some(two) = order.windows(2).find(|two| two[1].start < two[0].end) {
            let name = |p: &Placed| &h.tensors[p.tensor].name;
            return Err(GgufError::Corrupt(format!("tensors {} and {} overlap", name(&two[0]), name(&two[1]))));
        }
        self.order = order;
        self.next = 0;
        self.pos = 0;
        self.header = Some(h.sealed());
        Ok(())
    }

    fn consume(&mut self, mut chunk: &[u8], done: &mut Vec<StreamedTensor>) -> Result<()> {
        let h = self.header.as_ref().expect("header parsed");
        while !chunk.is_empty() && self.next < self.order.len() {
            #[cfg(test)]
            {
                self.steps += 1;
            }
            let Placed { tensor, start, end } = self.order[self.next];
            let info = &h.tensors[tensor];
            // How much of `chunk` lies before the file position `to`.
            let until = |to: u64| usize::try_from(to - self.pos).unwrap_or(usize::MAX).min(chunk.len());
            if self.pos < start {
                // Header tail / alignment padding before this tensor.
                let skip = until(start);
                chunk = &chunk[skip..];
                self.pos += skip as u64;
                continue;
            }
            if self.cur.is_empty() {
                let bytes = length(end - start)?;
                let given = self.cur.try_reserve_exact(bytes);
                given.map_err(|e| refused(format_args!("tensor {} of {bytes} bytes", info.name), e))?;
            }
            let take = until(end);
            self.cur.extend_from_slice(&chunk[..take]);
            chunk = &chunk[take..];
            self.pos += take as u64;
            if self.pos == end {
                done.push(StreamedTensor {
                    info: info.clone(),
                    bytes: std::mem::take(&mut self.cur),
                });
                self.next += 1;
            }
        }
        self.pos += chunk.len() as u64; // trailing bytes after the last tensor
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::{write_gguf, TensorWrite};
    use crate::{lookup_type, quantize_row_q1_0, MetaValue, TYPE_F32, TYPE_Q1_0};
    use std::collections::BTreeMap;

    fn sample() -> Vec<u8> {
        let mut meta = BTreeMap::new();
        meta.insert(
            "general.architecture".into(),
            MetaValue::String("qwen3".into()),
        );
        meta.insert("general.alignment".into(), MetaValue::U32(64));
        let mut q = vec![0u8; 36];
        let row: Vec<f32> = (0..128).map(|i| (i as f32) - 64.0).collect();
        quantize_row_q1_0(&row, &mut q[..18]);
        quantize_row_q1_0(&row, &mut q[18..]);
        write_gguf(
            &meta,
            &[
                TensorWrite {
                    name: "a".into(),
                    dims: vec![3],
                    ty: lookup_type(TYPE_F32).unwrap(),
                    data: [1.0f32, 2.0, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect(),
                },
                TensorWrite {
                    name: "b".into(),
                    dims: vec![128, 2],
                    ty: lookup_type(TYPE_Q1_0).unwrap(),
                    data: q,
                },
            ],
        )
        .unwrap()
    }

    fn run(bytes: &[u8], chunk: usize) -> Vec<StreamedTensor> {
        let mut s = TensorStream::new();
        let mut out = Vec::new();
        for c in bytes.chunks(chunk) {
            out.extend(s.push(c).unwrap());
        }
        out.extend(s.flush_header().unwrap());
        s.finish().unwrap();
        out
    }

    #[test]
    fn any_chunking_yields_the_same_tensors_as_the_file_reader() {
        let bytes = sample();
        let file = crate::GgufFile::from_bytes("m", bytes.clone()).unwrap();
        for chunk in [1usize, 7, 64, 1000, bytes.len()] {
            let got = run(&bytes, chunk);
            assert_eq!(got.len(), 2, "chunk {chunk}");
            assert_eq!(got[0].info.name, "a");
            assert_eq!(got[0].bytes, file.tensor_bytes("a").unwrap());
            assert_eq!(got[1].info.name, "b");
            assert_eq!(got[1].bytes.len(), 36);
            assert_eq!(got[1].bytes, file.tensor_bytes("b").unwrap());
        }
    }

    #[test]
    fn discarding_metadata_is_optional_and_keeps_the_tensor_index_and_partial_bytes() {
        let bytes = sample();
        let file = crate::GgufFile::from_bytes("m", bytes.clone()).unwrap();
        let (start, end) = file.header().span(file.header().tensor("b").unwrap()).unwrap();
        let split = start as usize + 1;
        for discard in [false, true] {
            let mut stream = TensorStream::new();
            stream.discard_metadata(); // too early, no effect
            let first = stream.push(&bytes[..split]).unwrap();
            assert_eq!(first.len(), 1);
            assert_eq!(stream.header().unwrap().architecture(), Some("qwen3"));
            if discard {
                stream.discard_metadata();
            }
            assert!(stream.push(&bytes[split..end as usize - 1]).unwrap().is_empty());
            assert!(matches!(stream.finish(), Err(GgufError::Truncated)));
            let last = stream.push(&bytes[end as usize - 1..]).unwrap();
            stream.finish().unwrap();
            let header = stream.header().unwrap();
            assert_eq!(header.metadata.is_empty(), discard);
            assert_eq!(header.alignment, 64);
            assert_eq!(header.span(header.tensor("b").unwrap()).unwrap(), (start, end));
            assert_eq!(last.len(), 1);
            assert_eq!(last[0].bytes, file.tensor_bytes("b").unwrap());
        }
    }

    #[test]
    fn regression_one_file_of_a_model_in_several_is_refused_before_any_tensor() {
        // regression: the first part streamed to its end as a whole model. One whose later
        // part has only `output.weight` then loaded, with the embedding as its output.
        let tensor = |name: &str| TensorWrite {
            name: name.into(),
            dims: vec![2],
            ty: lookup_type(TYPE_F32).unwrap(),
            data: vec![0; 8],
        };
        let (embedding, output) = ([tensor("token_embd.weight"), tensor("output_norm.weight")], [tensor("output.weight")]);
        let parts = crate::writer::write_split_gguf(&BTreeMap::new(), &[&embedding, &output]).unwrap();
        for part in &parts {
            for chunk in [1, 50, part.len()] {
                let mut s = TensorStream::new();
                let refused = part.chunks(chunk).find_map(|c| s.push(c).err()).or_else(|| s.flush_header().err());
                assert!(matches!(refused, Some(GgufError::StreamOfPart { count: 2 })), "{refused:?}");
                assert!(s.finish().is_err(), "nothing was placed");
            }
        }
        // `split.count` of 1 is a whole model.
        let whole = crate::writer::write_split_gguf(&BTreeMap::new(), &[&embedding]).unwrap();
        assert_eq!(run(&whole[0], 50).len(), 2);
    }

    #[test]
    fn truncated_source_is_an_error() {
        let bytes = sample();
        let mut s = TensorStream::new();
        s.push(&bytes[..bytes.len() - 5]).unwrap();
        s.flush_header().unwrap();
        assert!(s.finish().is_err());
        assert!(!s.is_complete());
    }

    #[test]
    fn unknown_type_surfaces_with_tensor_name() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&crate::GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        let name = b"blk.0.ffn_up.weight";
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&128u64.to_le_bytes());
        buf.extend_from_slice(&77u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        // Surfaces from whichever call first parses the full header — here `push`.
        let mut s = TensorStream::new();
        let err = s.push(&buf).err().or_else(|| s.flush_header().err()).unwrap();
        let msg = err.to_string();
        assert!(msg.contains("77") && msg.contains("blk.0.ffn_up.weight"), "{msg}");
    }
}
