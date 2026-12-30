//! Reading an open file at a place, from many threads at once: each read brings its own
//! place, so none depends on where another left the file.

use std::fs::File;
use std::io;

/// Another handle to the open `file`, whatever its path holds now. Reads through one do not
/// wait for reads through the other.
#[cfg(unix)]
pub(crate) fn reopen(file: &File) -> io::Result<File> {
    // A positioned read takes no lock of the handle it shares.
    file.try_clone()
}

/// Another handle to the open `file`, whatever its path holds now. Windows runs the reads of
/// one file object one at a time, and a duplicated handle is the same object, so this asks for
/// a new object. A file system that has none to give is reported, and its reads queue.
#[cfg(windows)]
pub(crate) fn reopen(file: &File) -> io::Result<File> {
    reopen_with(file, 0).or_else(|why| {
        eprintln!("bfi: the model file cannot be opened a second time ({why}), so its reads run one at a time");
        file.try_clone()
    })
}

/// A handle to the open `file` whose reads go past the system's file cache, straight into the
/// memory they are given. `None` on a system where this reader has no such reads.
#[cfg(not(windows))]
pub(crate) fn reopen_uncached(_file: &File) -> io::Result<Option<File>> {
    Ok(None)
}

/// A handle to the open `file` whose reads go past the system's file cache, straight into the
/// memory they are given. Each such read starts at a whole sector of the file, has a length of
/// whole sectors, and goes to an address on one.
#[cfg(windows)]
pub(crate) fn reopen_uncached(file: &File) -> io::Result<Option<File>> {
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    reopen_with(file, FILE_FLAG_NO_BUFFERING).map(Some)
}

/// A new file object for the open `file`, for reading, with these `FILE_FLAG_*`.
#[cfg(windows)]
fn reopen_with(file: &File, flags: u32) -> io::Result<File> {
    use std::ffi::c_void;
    use std::os::windows::io::{AsRawHandle, HandleOrInvalid, OwnedHandle};

    #[link(name = "kernel32")]
    extern "system" {
        fn ReOpenFile(original: *mut c_void, access: u32, share: u32, flags: u32) -> *mut c_void;
    }
    const GENERIC_READ: u32 = 0x8000_0000;
    /// Others may read, write and delete it: what `File::open` allows them.
    const SHARE_ALL: u32 = 7;

    // SAFETY: `file` keeps its handle open for the call, and nothing else owns the result.
    let opened = unsafe { HandleOrInvalid::from_raw_handle(ReOpenFile(file.as_raw_handle(), GENERIC_READ, SHARE_ALL, flags)) };
    OwnedHandle::try_from(opened).map(File::from).map_err(|_| io::Error::last_os_error())
}

/// Read bytes of `file` from `offset` into `out`: how many, which is 0 at the file's end.
#[cfg(unix)]
pub(crate) fn read_at(file: &File, out: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, out, offset)
}

/// Read bytes of `file` from `offset` into `out`: how many, which is 0 at the file's end. This
/// also moves the file's own position, which nothing uses.
#[cfg(windows)]
pub(crate) fn read_at(file: &File, out: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, out, offset)
}

/// Fill `out` with the bytes of `file` from `offset`. A file that ends before is an
/// `UnexpectedEof`.
pub(crate) fn read_exact_at(file: &File, mut out: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !out.is_empty() {
        match read_at(file, out, offset) {
            Ok(0) => return Err(ends_before()),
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

/// The error of a file that ends before the bytes asked for.
pub(crate) fn ends_before() -> io::Error {
    io::Error::new(io::ErrorKind::UnexpectedEof, "the file ends before the bytes asked for")
}
