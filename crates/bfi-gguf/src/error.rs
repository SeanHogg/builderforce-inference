use std::collections::TryReserveError;
use std::{fmt, io};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("not a GGUF file (bad magic)")]
    BadMagic,
    #[error("unsupported GGUF version {0} (need 2 or 3)")]
    UnsupportedVersion(u32),
    #[error("unexpected end of GGUF data")]
    Truncated,
    /// The header does not end within `limit` bytes, or its values take more than that in
    /// memory.
    #[error("the GGUF header takes more than {limit} bytes")]
    HeaderTooLarge { limit: usize },
    /// The bytes are all there, and cannot be right (or not on this platform).
    #[error("corrupt GGUF: {0}")]
    Corrupt(String),
    #[error("unknown metadata value type {0}")]
    UnknownValueType(u32),
    #[error("unknown GGML type id {id} on tensor {tensor}")]
    UnknownGgmlType { id: u32, tensor: String },
    #[error("unknown GGML type id {0}")]
    UnknownGgmlTypeId(u32),
    #[error("tensor {0} not found")]
    MissingTensor(String),
    #[error("tensor {tensor}: type {ty} block size {block_bytes} does not divide data length {len}")]
    UnevenBlocks {
        tensor: String,
        ty: String,
        block_bytes: usize,
        len: usize,
    },
    /// A file of a model in several parts, and why the model does not open with it.
    #[error("{file}: {why}")]
    Part { file: String, why: String },
    /// A stream of one file of a model in several: the rest would never arrive.
    #[error("the model is in {count} files, and a model can be streamed from one file only: merge them first")]
    StreamOfPart { count: u16 },
    /// Bytes asked for that `tensor` does not have, or that do not fill the buffer given.
    #[error("tensor {tensor} has {len} bytes; asked for {start}..{end} into a buffer of {room}")]
    TensorRange { tensor: String, len: u64, start: u64, end: u64, room: usize },
    #[error("{file}: tensor {tensor}: {source}")]
    TensorRead { file: String, tensor: String, source: io::Error },
    #[error("io: {0}")]
    Io(#[from] io::Error),
}

pub type Result<T> = std::result::Result<T, GgufError>;

/// The error of memory for `what` that the allocator did not give.
pub(crate) fn refused(what: fmt::Arguments<'_>, e: TryReserveError) -> GgufError {
    io::Error::new(io::ErrorKind::OutOfMemory, format!("{what}: {e}")).into()
}

/// A 64-bit GGUF length as this platform's `T`: one that does not fit (over 4 GiB on
/// wasm32) is an error, never cut to its low bits.
pub(crate) fn length<T: TryFrom<u64>>(n: u64) -> Result<T> {
    T::try_from(n).map_err(|_| GgufError::Corrupt(format!("a length of {n} does not fit this platform")))
}
