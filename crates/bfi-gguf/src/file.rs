use std::path::{Path, PathBuf};

use crate::error::{GgufError, Result};
use crate::header::{ModelHeader, TensorInfo};
use crate::source::ByteSource;
use crate::types::{dequant_tensor, require_type, GgmlType};

/// A parsed GGUF over a [`ByteSource`]. The header is parsed once; tensor bytes
/// are borrowed from the source (a memory map natively, an owned buffer on wasm32).
pub struct GgufFile {
    pub path: PathBuf,
    header: ModelHeader,
    bytes: std::sync::OnceLock<ByteSource>,
    #[cfg(not(target_arch = "wasm32"))]
    window: Option<(std::fs::File, usize)>,
}

impl GgufFile {
    /// Open a file. Native: zero-copy `mmap`. wasm32: there is no filesystem in
    /// the browser, so this only works under WASI-like hosts; browser callers use
    /// [`GgufFile::from_bytes`] or [`crate::TensorStream`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        #[cfg(not(target_arch = "wasm32"))]
        let bytes = ByteSource::map(&std::fs::File::open(&path)?)?;
        #[cfg(target_arch = "wasm32")]
        let bytes = ByteSource::Owned(std::fs::read(&path)?);
        Self::from_source(path, bytes)
    }

    /// Parse GGUF bytes the caller already holds (any target).
    pub fn from_bytes(name: impl Into<PathBuf>, bytes: Vec<u8>) -> Result<Self> {
        Self::from_source(name.into(), ByteSource::Owned(bytes))
    }

    fn from_source(path: PathBuf, bytes: ByteSource) -> Result<Self> {
        let header = ModelHeader::from_bytes(&bytes)?.sealed();
        Ok(Self {
            path,
            header,
            bytes: bytes.into(),
            #[cfg(not(target_arch = "wasm32"))]
            window: None,
        })
    }

    /// Open for one-pass weight placement. Keep the original file handle, never re-open
    /// the path. Drop the header map before any tensor is placed so source pages do not
    /// accumulate beside a model expanded to f32. Use [`Self::with_tensor_bytes`] to
    /// bound each view's lifetime. A persistent borrow still works via a lazy full map.
    pub fn open_windowed(path: impl AsRef<Path>) -> Result<Self> {
        #[cfg(target_arch = "wasm32")]
        return Self::open(path);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let path = path.as_ref().to_path_buf();
            let file = std::fs::File::open(&path)?;
            let bytes = ByteSource::map(&file)?;
            let header = ModelHeader::from_bytes(&bytes)?.sealed();
            Ok(Self { path, header, bytes: Default::default(), window: Some((file, bytes.len())) })
        }
    }

    pub fn header(&self) -> &ModelHeader {
        &self.header
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.header.tensor(name)
    }

    pub fn tensor_type(&self, name: &str) -> Result<&'static GgmlType> {
        let t = self.header.tensor(name)?;
        require_type(t.ggml_type, name)
    }

    fn range(&self, name: &str, len: usize) -> Result<std::ops::Range<usize>> {
        let (start, end) = self.header.span(self.header.tensor(name)?)?;
        if end > len as u64 {
            return Err(GgufError::Truncated);
        }
        Ok(start as usize..end as usize)
    }

    /// A scoped borrow. If a range cannot be mapped, fall back to the original full map.
    pub fn with_tensor_bytes<T>(&self, name: &str, place: impl FnOnce(&[u8]) -> T) -> Result<T> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((file, len)) = &self.window {
            let range = self.range(name, *len)?;
            if range.is_empty() {
                return Ok(place(&[]));
            }
            if self.bytes.get().is_none() {
                if let Ok(view) = ByteSource::map_range(file, range.start as u64, range.len()) {
                    return Ok(place(&view));
                }
            }
        }
        Ok(place(self.tensor_bytes(name)?))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((file, _)) = &self.window {
            if self.bytes.get().is_none() {
                // A concurrent full-map request may have installed the same file first.
                let _ = self.bytes.set(ByteSource::map(file)?);
            }
        }
        let bytes = self.bytes.get().expect("owned bytes or a mapped file");
        Ok(&bytes[self.range(name, bytes.len())?])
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
