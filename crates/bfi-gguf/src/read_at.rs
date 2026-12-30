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
    let opened = unsafe { HandleOrInvalid::from_raw_handle(ReOpenFile(file.as_raw_handle(), GENERIC_READ, SHARE_ALL, 0)) };
    match OwnedHandle::try_from(opened) {
        Ok(handle) => Ok(File::from(handle)),
        Err(_) => {
            let why = io::Error::last_os_error();
            eprintln!("bfi: the model file cannot be opened a second time ({why}), so its reads run one at a time");
            file.try_clone()
        }
    }
}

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
