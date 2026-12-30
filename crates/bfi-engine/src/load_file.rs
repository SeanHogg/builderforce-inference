//! `modelPath`: a model whose weights are read from its file, by path, and not from the stream
//! the host gives with it. Only a file can be read again later, which the experts of a model
//! larger than memory need, and only a path leads to the other parts of a model in several.
//!
//! The stream shows that the path leads to the same model: its header must be the file's, byte
//! for byte. The path is opened once, before that, and the weights come from the file it led to
//! then, whatever is put in its place later. Not noticed is a file with the same header and other
//! weights, such as another training run of one model whose names and sizes are all the same.

use std::sync::Arc;

use bfi_gguf::{GgufError, GgufFile, StreamedTensor, TensorInfo};

use crate::errors::{error, gguf, EngineError, Kind};
use crate::stream::{ByteSource, TensorSink};

/// Give `sink` the tensors it wants of the model at `path`, once the start of `source` has shown
/// to be the same. The rest of `source` is not read. `on_progress` counts the tensors' bytes.
pub(crate) async fn read(
    path: &str,
    source: &mut impl ByteSource,
    on_progress: &mut dyn FnMut(f64, f64),
    sink: &mut impl TensorSink,
) -> Result<(), EngineError> {
    let named = |e: GgufError| of_file(path, e);
    let file = Arc::new(open(path)?);
    let start = file.header_bytes().map_err(named)?;
    if !starts_with(source, &start).await? {
        return Err(error(Kind::LoadFailed, format!("modelPath {path} is not the file of this stream: their headers differ")));
    }
    source.skip_rest().await?;

    let header = file.header();
    sink.opened(&file);
    sink.accept(header, Vec::new()).await?;
    let wanted: Vec<&TensorInfo> = header.tensors.iter().filter(|info| sink.wants(&info.name)).collect();
    let sizes = wanted.iter().map(|info| info.nbytes()).collect::<Result<Vec<u64>, _>>().map_err(named)?;
    let total: f64 = sizes.iter().map(|&n| n as f64).sum();
    let mut loaded = 0f64;
    for (info, size) in wanted.into_iter().zip(sizes) {
        source.still_wanted()?;
        let bytes = tensor_bytes(&file, info, size).map_err(named)?;
        sink.accept(header, vec![StreamedTensor { info: info.clone(), bytes }]).await?;
        loaded += size as f64;
        on_progress(loaded, total);
    }
    Ok(())
}

/// The model at `path`, the other files of one in several parts included. Only headers are read.
pub(crate) fn open(path: &str) -> Result<GgufFile, EngineError> {
    GgufFile::open_windowed(path).map_err(|e| of_file(path, e))
}

/// `e`, naming the file it is about.
fn of_file(path: &str, e: GgufError) -> EngineError {
    gguf(e).noting(format_args!("modelPath {path}"))
}

/// Whether `source` begins with `start`; it is read until that is known.
async fn starts_with(source: &mut impl ByteSource, mut start: &[u8]) -> Result<bool, EngineError> {
    while !start.is_empty() {
        let Some(chunk) = source.next_chunk().await? else { return Ok(false) };
        let (now, later) = start.split_at(chunk.len().min(start.len()));
        if !chunk.starts_with(now) {
            return Ok(false);
        }
        start = later;
    }
    Ok(true)
}

/// All `size` bytes of a tensor. Memory that is not there is an error, not the end of the host.
fn tensor_bytes(file: &GgufFile, info: &TensorInfo, size: u64) -> Result<Vec<u8>, GgufError> {
    let too_large = || {
        let why = format!("tensor {}: no memory for its {size} bytes", info.name);
        GgufError::from(std::io::Error::new(std::io::ErrorKind::OutOfMemory, why))
    };
    let len = usize::try_from(size).map_err(|_| too_large())?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).map_err(|_| too_large())?;
    bytes.resize(len, 0);
    file.read_tensor_range(&info.name, 0..size, &mut bytes)?;
    Ok(bytes)
}
