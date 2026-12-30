use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};

use crate::error::{GgufError, Result};
use crate::header::{ModelHeader, TensorInfo};
use crate::parts::{Part, Parts};
use crate::types::{dequant_tensor, require_type, GgmlType};

/// A parsed GGUF over one [`crate::ByteSource`], or one for each part of the model. The
/// header is parsed once; tensor bytes are borrowed from the source (a memory map natively,
/// an owned buffer on wasm32).
pub struct GgufFile {
    pub path: PathBuf,
    header: ModelHeader,
    bytes: Parts,
}

impl GgufFile {
    /// Open a file. Native: zero-copy `mmap`. wasm32: there is no filesystem in
    /// the browser, so this only works under WASI-like hosts; browser callers use
    /// [`GgufFile::from_bytes`] or [`crate::TensorStream`].
    ///
    /// A model in several parts is opened by its first (`<name>-00001-of-0000N.gguf`); the
    /// others must be beside it. Its header and tensors then read as those of one file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::of_files(path.as_ref(), true)
    }

    /// Parse GGUF bytes the caller already holds (any target): a whole model's, since there is
    /// nowhere to look for the other parts of one.
    pub fn from_bytes(name: impl Into<PathBuf>, bytes: Vec<u8>) -> Result<Self> {
        let path = name.into();
        let mut parts = Parts::default();
        let no_other = |_: &Path| -> Result<ModelHeader> { Err(io::Error::from(io::ErrorKind::NotFound).into()) };
        let header = parts.own(&path, bytes)?.with_parts(&path, no_other)?.sealed();
        Ok(Self { path, header, bytes: parts })
    }

    /// Open for one-pass weight placement. Keep the original file handle, never re-open
    /// the path. Drop the header map before any tensor is placed so source pages do not
    /// accumulate beside a model expanded to f32. Use [`Self::with_tensor_bytes`] to
    /// bound each view's lifetime. A persistent borrow still works via a lazy full map.
    pub fn open_windowed(path: impl AsRef<Path>) -> Result<Self> {
        Self::of_files(path.as_ref(), false)
    }

    /// The model whose only or first file is at `path`.
    fn of_files(path: &Path, keep_map: bool) -> Result<Self> {
        let mut bytes = Parts::default();
        let mut read = |file: &Path| bytes.open(file, keep_map);
        let header = read(path)?.with_parts(path, read)?.sealed();
        Ok(Self { path: path.to_path_buf(), header, bytes })
    }

    /// The same open files over handles of their own, for a thread that reads beside others with
    /// [`Self::read_tensor_range`]. It knows the tensors, and none of the metadata.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn reopened(&self) -> Result<Self> {
        let ModelHeader { version, alignment, tensors, tensor_data_offset, .. } = &self.header;
        let header = ModelHeader {
            version: *version,
            alignment: *alignment,
            metadata: Default::default(),
            tensors: tensors.clone(),
            tensor_data_offset: *tensor_data_offset,
            index: Default::default(),
        };
        Ok(Self { path: self.path.clone(), header: header.sealed(), bytes: self.bytes.reopened()? })
    }

    /// Every tensor of the model. In a model in several parts, a tensor's `offset` counts from
    /// the tensor data of its own file, which only this reader knows.
    pub fn header(&self) -> &ModelHeader {
        &self.header
    }

    /// The model's only or first file up to its first tensor's bytes, read from the file that was
    /// opened. Of a file that ends before that, all of it.
    pub fn header_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.bytes.first().header_bytes()?)
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.header.tensor(name)
    }

    pub fn tensor_type(&self, name: &str) -> Result<&'static GgmlType> {
        let t = self.header.tensor(name)?;
        require_type(t.ggml_type, name)
    }

    /// The file with the tensor `name`, and where in it the tensor's bytes start and end.
    fn locate(&self, name: &str) -> Result<(&Part, (u64, u64))> {
        let place = self.header.find_place(name).ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        let part = self.bytes.with_tensor(place);
        Ok((part, self.header.tensors[place].span_from(part.data_offset)?))
    }

    /// A scoped borrow. If a range cannot be mapped, fall back to the original full map.
    pub fn with_tensor_bytes<T>(&self, name: &str, place: impl FnOnce(&[u8]) -> T) -> Result<T> {
        let (part, span) = self.locate(name)?;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(view) = part.view(span)? {
            return Ok(place(&view));
        }
        Ok(place(part.slice(span)?))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let (part, span) = self.locate(name)?;
        part.slice(span)
    }

    /// Fill `out` with the bytes at `range` of the tensor `name`, counted from the tensor's
    /// start. This is a read of the file that was opened, not of a memory map: it leaves no
    /// pages of the model in this process, and any number of threads may read at once. Bytes
    /// the caller gave ([`Self::from_bytes`]) are copied.
    pub fn read_tensor_range(&self, name: &str, range: Range<u64>, out: &mut [u8]) -> Result<()> {
        let (part, offset, _) = self.place_of(name, range, |len| len == out.len(), out.len())?;
        part.read_exact(offset, out).map_err(|e| unread(part, name, e))
    }

    /// The file with the bytes at `range` of the tensor `name`, where in it they start, and how
    /// many they are. Refused when the tensor does not have them, or a buffer of `room` bytes
    /// does not suit that many.
    pub(crate) fn place_of(&self, name: &str, range: Range<u64>, suits: impl FnOnce(usize) -> bool, room: usize) -> Result<(&Part, u64, usize)> {
        let (part, (start, end)) = self.locate(name)?;
        let len = end - start;
        let asked = range.end.checked_sub(range.start).and_then(|n| usize::try_from(n).ok());
        match asked {
            Some(asked) if range.end <= len && suits(asked) => Ok((part, start + range.start, asked)),
            _ => Err(GgufError::TensorRange { tensor: name.to_string(), len, start: range.start, end: range.end, room }),
        }
    }

    /// The same open files for a [`crate::TensorReader`], and why their reads go through the
    /// system's file cache, if a file was refused another way.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn reopened_uncached(&self) -> Result<(Self, io::Result<()>)> {
        let mut again = self.reopened()?;
        let uncached = again.bytes.open_uncached();
        Ok((again, uncached))
    }

    /// Refuses a file that was written to since the model was opened, which then may hold other
    /// weights in the tensor `name`'s place. Asked after a read, this vouches for what was read,
    /// as far as the file system notes the time of each change.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn check_unchanged(&self, name: &str) -> Result<()> {
        let (part, _) = self.locate(name)?;
        part.check_unchanged().map_err(|e| unread(part, name, e))
    }

    pub fn dequant_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.header.tensor(name)?;
        let ty = require_type(t.ggml_type, name)?;
        let bytes = self.tensor_bytes(name)?;
        let n = t.n_elems() as usize;
        let mut out = vec![0.0f32; n];
        dequant_tensor(ty, bytes, &mut out)?;
        Ok(out)
    }
}

/// Why the bytes of the tensor `name` in `part` cannot be used.
pub(crate) fn unread(part: &Part, name: &str, source: io::Error) -> GgufError {
    GgufError::TensorRead { file: part.path.display().to_string(), tensor: name.to_string(), source }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::{write_gguf, TensorWrite};
    use crate::{lookup_type, MetaValue, TYPE_F32};
    use std::collections::BTreeMap;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn regression_windowed_placement_keeps_no_full_mapping_and_borrows_the_same_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.gguf");
        let tensors: Vec<_> = [("wide", 75_000), ("tail", 7)].into_iter().map(|(name, len)| TensorWrite {
            name: name.into(),
            dims: vec![len],
            ty: lookup_type(TYPE_F32).unwrap(),
            data: (0..len * 4).map(|i| i as u8).collect(),
        }).collect();
        let bytes = write_gguf(&BTreeMap::new(), &tensors).unwrap();
        std::fs::write(&path, &bytes).unwrap();
        let mut file = GgufFile::open_windowed(&path).unwrap();
        file.path = dir.path().join("never-reopen-by-name");
        for tensor in tensors.iter().rev() {
            file.with_tensor_bytes(&tensor.name, |data| assert_eq!(data, tensor.data.as_slice())).unwrap();
            assert!(file.bytes.get().is_none(), "placing a tensor retained the full source");
        }
        // Persistent public borrows still work and share one mapping.
        let wide = file.tensor_bytes("wide").unwrap();
        assert_eq!(file.tensor_bytes("tail").unwrap(), tensors[1].data.as_slice());
        assert_eq!(wide, tensors[0].data.as_slice());

        let short = dir.path().join("short.gguf");
        std::fs::write(&short, &bytes[..bytes.len() - 1]).unwrap();
        let short = GgufFile::open_windowed(short).unwrap();
        assert!(matches!(short.with_tensor_bytes("tail", |_| ()), Err(GgufError::Truncated)));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_positioned_read_maps_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.gguf");
        std::fs::write(&path, crate::hostile_tests::floats(3).1).unwrap();
        let file = GgufFile::open_windowed(&path).unwrap();
        file.read_tensor_range("blk.1.w", 0..4, &mut [0xff; 4]).unwrap();
        assert!(file.bytes.get().is_none());
    }

    #[test]
    fn from_bytes_reads_tensors_without_a_file() {
        let mut meta = BTreeMap::new();
        meta.insert(
            "general.architecture".into(),
            MetaValue::String("qwen3".into()),
        );
        let bytes = write_gguf(
            &meta,
            &[TensorWrite {
                name: "w".into(),
                dims: vec![2],
                ty: lookup_type(TYPE_F32).unwrap(),
                data: [1.5f32.to_le_bytes(), (-2.0f32).to_le_bytes()].concat(),
            }],
        )
        .unwrap();
        let f = GgufFile::from_bytes("mem.gguf", bytes).unwrap();
        assert_eq!(f.header().architecture(), Some("qwen3"));
        assert_eq!(f.dequant_f32("w").unwrap(), vec![1.5, -2.0]);
        assert_eq!(f.tensor_bytes("w").unwrap().len(), 8);
    }
}
