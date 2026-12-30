//! Reading an open file at a place, from many threads at once: each read brings its own
//! place, so none depends on where another left the file.

use std::fs::File;
use std::io;

/// Fill `out` with the bytes of `file` from `offset`. A file that ends before is an
/// `UnexpectedEof`.
#[cfg(unix)]
pub(crate) fn read_exact_at(file: &File, out: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, out, offset)
}

/// Fill `out` with the bytes of `file` from `offset`. A file that ends before is an
/// `UnexpectedEof`. A read here also moves the file's own position, which nothing uses.
#[cfg(windows)]
pub(crate) fn read_exact_at(file: &File, mut out: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !out.is_empty() {
        match file.seek_read(out, offset) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the file ends before the bytes asked for")),
            Ok(n) => {
                out = &mut std::mem::take(&mut out)[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}
