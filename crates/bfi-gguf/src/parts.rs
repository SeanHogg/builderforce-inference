//! The open files of one model, and which of them holds a tensor. Most models are one file.

#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
#[cfg(not(target_arch = "wasm32"))]
use std::time::SystemTime;

use crate::error::{GgufError, Result};
use crate::header::ModelHeader;
#[cfg(not(target_arch = "wasm32"))]
use crate::read_at::{read_exact_at, reopen, reopen_uncached};
use crate::source::ByteSource;

/// A model's files, in the order their tensors have in the model's header.
#[derive(Default)]
pub(crate) struct Parts {
    files: Vec<Part>,
    /// Tensors of all `files` together.
    tensors: usize,
}

/// One open file. A place in it is counted from the file's start.
pub(crate) struct Part {
    pub(crate) path: PathBuf,
    /// Where its first tensor is in the model's header.
    first_tensor: usize,
    /// Where its tensor bytes begin.
    pub(crate) data_offset: u64,
    /// The whole file: owned bytes, or a map, which a windowed file has only once asked.
    whole: OnceLock<ByteSource>,
    /// None for bytes a caller gave.
    #[cfg(not(target_arch = "wasm32"))]
    file: Option<Opened>,
}

/// A file as it was when it was opened.
#[cfg(not(target_arch = "wasm32"))]
struct Opened {
    file: File,
    len: usize,
    /// `None` where the file system keeps no such time.
    modified: Option<SystemTime>,
    /// Another handle, whose reads go past the system's file cache. Only a
    /// [`crate::TensorReader`] asks for it.
    uncached: Option<File>,
}

impl Parts {
    /// Open the model's next file: its own header. Its map is dropped again unless
    /// `keep_map`; the handle stays, and the path is never opened again.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn open(&mut self, path: &Path, keep_map: bool) -> Result<ModelHeader> {
        let file = File::open(path)?;
        // Before the header is read, so a change from there on is noticed.
        let modified = file.metadata()?.modified().ok();
        let map = ByteSource::map(&file)?;
        let header = ModelHeader::from_bytes(&map)?;
        let len = map.len();
        let whole = if keep_map { OnceLock::from(map) } else { OnceLock::new() };
        self.add(path, &header, whole).file = Some(Opened { file, len, modified, uncached: None });
        Ok(header)
    }

    /// There is no map on wasm32: the file is read whole.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn open(&mut self, path: &Path, _keep_map: bool) -> Result<ModelHeader> {
        self.own(path, std::fs::read(path)?)
    }

    /// Take `bytes` as the model's next file: its own header.
    pub(crate) fn own(&mut self, path: &Path, bytes: Vec<u8>) -> Result<ModelHeader> {
        let header = ModelHeader::from_bytes(&bytes)?;
        self.add(path, &header, OnceLock::from(ByteSource::Owned(bytes)));
        Ok(header)
    }

    /// The same files over other handles ([`reopen`]), none of them mapped.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn reopened(&self) -> io::Result<Self> {
        let again = |part: &Part| -> io::Result<Part> {
            let Some(Opened { file, len, modified, .. }) = &part.file else {
                let why = format!("{} was given as bytes: there is no file to open again", part.path.display());
                return Err(io::Error::new(io::ErrorKind::Unsupported, why));
            };
            let file = Some(Opened { file: reopen(file)?, len: *len, modified: *modified, uncached: None });
            Ok(Part { path: part.path.clone(), first_tensor: part.first_tensor, data_offset: part.data_offset, whole: OnceLock::new(), file })
        };
        Ok(Self { files: self.files.iter().map(again).collect::<io::Result<_>>()?, tensors: self.tensors })
    }

    /// Ask for a handle past the system's file cache for every file ([`Part::uncached`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn open_uncached(&mut self) -> io::Result<()> {
        for Opened { file, uncached, .. } in self.files.iter_mut().filter_map(|part| part.file.as_mut()) {
            *uncached = reopen_uncached(file)?;
        }
        Ok(())
    }

    fn add(&mut self, path: &Path, header: &ModelHeader, whole: OnceLock<ByteSource>) -> &mut Part {
        self.files.push(Part {
            path: path.to_path_buf(),
            first_tensor: self.tensors,
            data_offset: header.tensor_data_offset,
            whole,
            #[cfg(not(target_arch = "wasm32"))]
            file: None,
        });
        self.tensors += header.tensors.len();
        self.files.last_mut().expect("just added")
    }

    /// The model's only or first file.
    pub(crate) fn first(&self) -> &Part {
        &self.files[0]
    }

    /// The file with the tensor at `place` in the model's header.
    pub(crate) fn with_tensor(&self, place: usize) -> &Part {
        // The last file that starts at or before it: a file may have no tensors.
        let after = self.files.partition_point(|part| part.first_tensor <= place);
        &self.files[after - 1]
    }

    /// The first whole file that is held, if any is.
    #[cfg(test)]
    pub(crate) fn get(&self) -> Option<&ByteSource> {
        self.files.iter().find_map(|part| part.whole.get())
    }
}

/// `span` in a file of `len` bytes.
fn inside((start, end): (u64, u64), len: usize) -> Result<Range<usize>> {
    if end > len as u64 {
        return Err(GgufError::Truncated);
    }
    Ok(start as usize..end as usize)
}

impl Part {
    /// The bytes at `span`, for as long as the file is open: the whole file is mapped for them.
    pub(crate) fn slice(&self, span: (u64, u64)) -> Result<&[u8]> {
        #[cfg(not(target_arch = "wasm32"))]
        if let (None, Some(Opened { file, .. })) = (self.whole.get(), &self.file) {
            // A concurrent request may have installed the same map first.
            let _ = self.whole.set(ByteSource::map(file)?);
        }
        let bytes = self.whole.get().expect("owned bytes or a mapped file");
        Ok(&bytes[inside(span, bytes.len())?])
    }

    /// A map of just `span`. `None` where the whole file is held, or a range cannot be mapped:
    /// [`Self::slice`] has it then.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn view(&self, span: (u64, u64)) -> Result<Option<ByteSource>> {
        let (None, Some(Opened { file, len, .. })) = (self.whole.get(), &self.file) else { return Ok(None) };
        let range = inside(span, *len)?;
        if range.is_empty() {
            return Ok(Some(ByteSource::Owned(Vec::new())));
        }
        Ok(ByteSource::map_range(file, range.start as u64, range.len()).ok())
    }

    /// Refuses a file that was written to since it was opened, by its length and the time of its
    /// last change. Bytes a caller gave do not change.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn check_unchanged(&self) -> io::Result<()> {
        let Some(Opened { file, len, modified, .. }) = &self.file else { return Ok(()) };
        let now = file.metadata()?;
        if now.len() == *len as u64 && now.modified().ok() == *modified {
            return Ok(());
        }
        Err(io::Error::other("the file has changed since the model was loaded; load the model again"))
    }

    /// The handle past the system's file cache, where [`Parts::open_uncached`] got one.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn uncached(&self) -> Option<&File> {
        self.file.as_ref()?.uncached.as_ref()
    }

    /// Its size when it was opened.
    fn len(&self) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(Opened { len, .. }) = &self.file {
            return *len;
        }
        self.whole.get().expect("bytes without a file are owned").len()
    }

    /// What it has before its tensor bytes. The padding there may be missing at the file's end.
    pub(crate) fn header_bytes(&self) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0; self.data_offset.min(self.len() as u64) as usize];
        self.read_exact(0, &mut bytes)?;
        Ok(bytes)
    }

    /// Fill `out` from `offset`: a read of the open file, not of a map, or a copy of owned bytes.
    pub(crate) fn read_exact(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(Opened { file, .. }) = &self.file {
            return read_exact_at(file, out, offset);
        }
        let bytes: &[u8] = self.whole.get().expect("bytes without a file are owned");
        let start = usize::try_from(offset).ok();
        let asked = start.and_then(|start| bytes.get(start..start.checked_add(out.len())?));
        out.copy_from_slice(asked.ok_or(io::ErrorKind::UnexpectedEof)?);
        Ok(())
    }
}
