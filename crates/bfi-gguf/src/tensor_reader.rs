//! Reads of a model's tensors for one thread that makes many of them, into memory it keeps.
//!
//! Where the system has such reads (Windows here), they go past its file cache, straight into
//! that memory: the bytes are not copied, and no second copy of the model fills the system's
//! memory. A drive or file system that refuses them is read through the cache instead, and so is
//! a single range that the system cannot read past it just then.

use std::fs::File;
use std::io;
use std::ops::Range;
use std::sync::Once;

use crate::error::Result;
use crate::file::{unread, GgufFile};
use crate::read_at::{ends_before, read_at};
use crate::wide_range::{block_of, read_room, BLOCK};

/// The most one read asks for: whole blocks, and less than the system takes at once.
const MOST_AT_ONCE: usize = 1 << 30;

/// See the module doc. It has file handles of its own ([`GgufFile::reopened`]).
pub struct TensorReader {
    file: GgufFile,
    /// Reads go through the system's file cache: another way was refused.
    cached: bool,
}

impl TensorReader {
    pub fn new(file: &GgufFile) -> Result<Self> {
        let (file, uncached) = file.reopened_uncached()?;
        if let Err(why) = &uncached {
            say_cached(why);
        }
        Ok(Self { file, cached: uncached.is_err() })
    }

    /// The bytes at `range` of the tensor `name`, counted from the tensor's start. They are read
    /// into `room`, which has [`read_room`] bytes or more for them; what else it holds then is
    /// not specified.
    pub fn read<'r>(&mut self, name: &str, range: Range<u64>, room: &'r mut [u8]) -> Result<&'r [u8]> {
        self.read_by(name, range, room, read_at)
    }

    /// [`GgufFile::check_unchanged`] of the files read here.
    pub fn check_unchanged(&self, name: &str) -> Result<()> {
        self.file.check_unchanged(name)
    }

    /// [`Self::read`] with `uncached` for the reads past the cache.
    fn read_by<'r>(
        &mut self,
        name: &str,
        range: Range<u64>,
        room: &'r mut [u8],
        mut uncached: impl FnMut(&File, &mut [u8], u64) -> io::Result<usize>,
    ) -> Result<&'r [u8]> {
        let bytes = room.len();
        let (part, offset, len) = self.file.place_of(name, range, |len| read_room(len as u64) <= bytes as u64, bytes)?;
        if let (false, Some(file)) = (self.cached, part.uncached()) {
            match read_blocks(room, offset, len, |out, at| uncached(file, out, at)) {
                Ok(at) => return Ok(&room[at]),
                Err(e) => match refusal(&e) {
                    Some(Refusal::ForGood) => {
                        say_cached(&e);
                        self.cached = true;
                    }
                    Some(Refusal::ThisOnce) => say_some_cached(&e),
                    None => return Err(unread(part, name, e)),
                },
            }
        }
        let out = &mut room[..len];
        part.read_exact(offset, out).map_err(|e| unread(part, name, e))?;
        Ok(out)
    }
}

/// Read the whole blocks of a file around its `len` bytes from `offset` into `room`, from the
/// first block's edge there: where in `room` those bytes are. `read` is given whole blocks, and
/// gives fewer bytes at the file's end.
fn read_blocks(
    room: &mut [u8],
    offset: u64,
    len: usize,
    mut read: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
) -> io::Result<Range<usize>> {
    const STEP: usize = BLOCK as usize;
    let (first, before) = block_of(offset);
    let needed = before + len;
    let edge = room.as_ptr().align_offset(STEP);
    let blocks = &mut room[edge..][..needed.next_multiple_of(STEP)];
    let mut filled = 0;
    while len > 0 && filled < needed {
        let end = blocks.len().min(filled + MOST_AT_ONCE);
        match read(&mut blocks[filled..end], first + filled as u64) {
            // What the file does not have after the bytes asked for is not missed.
            Ok(n) if filled + n >= needed => break,
            Ok(n) if n < STEP => return Err(ends_before()),
            // The next read starts at a whole block again.
            Ok(n) => filled += n / STEP * STEP,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(edge + before..edge + needed)
}

/// How the system refuses a read past its cache.
enum Refusal {
    /// It does not take such reads of this file.
    ForGood,
    /// This one is to go through the cache, which says nothing about the next.
    ThisOnce,
}

/// The refusal that `e` is; `None` for a failure of the drive.
fn refusal(e: &io::Error) -> Option<Refusal> {
    // Windows names a request it does not take in one of these ways.
    const INVALID_FUNCTION: i32 = 1;
    const NOT_SUPPORTED: i32 = 50;
    const INVALID_PARAMETER: i32 = 87;
    const NO_ACCESS: i32 = 998;
    // Short of memory: a read past the cache keeps the caller's pages in place while it runs, which
    // one through the cache does not need. `ReadFile` names the first code for that, and the other
    // two are the general ones for a shortage.
    const NOT_ENOUGH_QUOTA: i32 = 1816;
    const WORKING_SET_QUOTA: i32 = 1453;
    const NO_SYSTEM_RESOURCES: i32 = 1450;
    // Windows asks for the same read through its cache.
    const IO_REISSUE_AS_CACHED: i32 = 3950;
    match e.raw_os_error()? {
        INVALID_FUNCTION | NOT_SUPPORTED | INVALID_PARAMETER | NO_ACCESS => Some(Refusal::ForGood),
        NOT_ENOUGH_QUOTA | WORKING_SET_QUOTA | NO_SYSTEM_RESOURCES | IO_REISSUE_AS_CACHED => Some(Refusal::ThisOnce),
        _ => None,
    }
}

/// Says once that some reads go through the system's file cache, and why the first did.
fn say_some_cached(why: &io::Error) {
    static SAID: Once = Once::new();
    SAID.call_once(|| eprintln!("bfi: a read of the model file past the system's file cache was refused ({why}), so such reads go through it"));
}

/// Says once that a model is read through the system's file cache, and why.
fn say_cached(why: &io::Error) {
    static SAID: Once = Once::new();
    SAID.call_once(|| eprintln!("bfi: the model file cannot be read past the system's file cache ({why}), so it is read through it"));
}

#[cfg(test)]
#[path = "tensor_reader_tests.rs"]
mod tests;
