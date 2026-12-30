//! Reads by whole blocks give the bytes asked for, wherever these are and wherever the memory
//! is, and a file that cannot be read so is read all the same.

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::*;
use crate::writer::{write_split_gguf, TensorWrite};
use crate::{lookup_type, GgufError, TYPE_F32};

const STEP: usize = BLOCK as usize;

/// Bytes that do not repeat by the block.
fn pattern(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8).collect()
}

/// `len` bytes of `file` from `offset`, by whole blocks into memory that starts `skew` bytes
/// after an edge, with no read giving more than `most` bytes.
fn by_blocks(file: &[u8], offset: usize, len: usize, skew: usize, most: usize) -> io::Result<Vec<u8>> {
    let mut memory = vec![0xee; read_room(len as u64) as usize + 2 * STEP];
    let from = memory.as_ptr().align_offset(STEP) + skew;
    let room = &mut memory[from..][..read_room(len as u64) as usize];
    let at = read_blocks(room, offset as u64, len, |out, at| {
        assert!(out.as_ptr().align_offset(STEP) == 0 && out.len().is_multiple_of(STEP) && at.is_multiple_of(BLOCK), "not whole blocks");
        let rest = file.get(at as usize..).unwrap_or_default();
        let n = rest.len().min(out.len()).min(most);
        out[..n].copy_from_slice(&rest[..n]);
        Ok(n)
    })?;
    Ok(room[at].to_vec())
}

#[test]
fn any_range_is_read_by_whole_blocks_into_memory_at_any_address() {
    let file = pattern(5 * STEP + 100);
    let edges = [0, 1, 511, 512, STEP - 1, STEP, STEP + 1, 3 * STEP - 7, 5 * STEP - 1, 5 * STEP, 5 * STEP + 99];
    for offset in edges {
        for len in [0, 1, 2, 33, STEP - 1, STEP, STEP + 1, 2 * STEP, file.len() - offset] {
            if offset + len > file.len() {
                continue;
            }
            for skew in [0, 1, 63, STEP - 1] {
                let got = by_blocks(&file, offset, len, skew, usize::MAX).unwrap();
                assert_eq!(got, &file[offset..offset + len], "{offset} + {len} at {skew}");
            }
        }
    }
}

#[test]
fn a_read_that_gives_less_goes_on_at_a_whole_block() {
    let file = pattern(4 * STEP + 9);
    for most in [STEP, STEP + 1, 2 * STEP - 1] {
        assert_eq!(by_blocks(&file, 5, file.len() - 5, 3, most).unwrap(), &file[5..], "{most}");
    }
}

#[test]
fn a_file_that_ends_before_the_bytes_asked_for_is_an_error() {
    // It ends inside a block, and on the edge of one.
    for size in [STEP + 9, 2 * STEP] {
        let file = pattern(size);
        for offset in [size - 1, size, size + STEP] {
            let e = by_blocks(&file, offset, 2, 0, usize::MAX).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{offset} of {size}");
        }
    }
}

/// A model in two files, with a tensor longer than a block in each, and what the tensors hold.
fn model(dir: &std::path::Path) -> (PathBuf, Vec<TensorWrite>) {
    let tensors: Vec<_> = [("a", 3000), ("b", 7), ("c", 5001)].into_iter().map(|(name, n)| TensorWrite {
        name: name.into(),
        dims: vec![n as u64],
        ty: lookup_type(TYPE_F32).unwrap(),
        data: pattern(4 * n),
    }).collect();
    let files = write_split_gguf(&BTreeMap::new(), &[&tensors[..2], &tensors[2..]]).unwrap();
    let path = |no: usize| dir.join(format!("m-{no:05}-of-00002.gguf"));
    for (no, bytes) in (1..).zip(files) {
        std::fs::write(path(no), bytes).unwrap();
    }
    (path(1), tensors)
}

/// Reads ranges of every tensor through `reader`, the file's last bytes among them.
fn check_ranges(reader: &mut TensorReader, tensors: &[TensorWrite]) {
    for TensorWrite { name, data, .. } in tensors {
        let len = data.len();
        for (start, end) in [(0, len), (0, 0), (1, len - 1), (len / 2, len), (len - 1, len)] {
            let mut room = vec![0xee; read_room((end - start) as u64) as usize];
            let got = reader.read(name, start as u64..end as u64, &mut room).unwrap();
            assert_eq!(got, &data[start..end], "{name} {start}..{end}");
        }
        reader.check_unchanged(name).unwrap();
    }
}

#[test]
fn a_reader_gives_the_bytes_of_every_tensor_to_the_end_of_each_file() {
    let dir = tempfile::tempdir().unwrap();
    let (path, tensors) = model(dir.path());
    let mut reader = TensorReader::new(&GgufFile::open_windowed(path).unwrap()).unwrap();
    check_ranges(&mut reader, &tensors);
    // This file system takes such reads, or the reader has said that it does not.
    reader.cached = true;
    check_ranges(&mut reader, &tensors);
}

#[test]
fn a_range_or_a_room_that_does_not_do_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut reader = TensorReader::new(&GgufFile::open_windowed(model(dir.path()).0).unwrap()).unwrap();
    let room = read_room(28) as usize;
    for (range, room) in [(0..29, room + STEP), (0..28, room - 1), (u64::MAX - 1..u64::MAX, room)] {
        let e = reader.read("b", range, &mut vec![0; room]).unwrap_err();
        assert!(matches!(e, GgufError::TensorRange { len: 28, room: got, .. } if got == room), "{e}");
    }
}

#[test]
fn a_file_cut_short_names_the_file_and_the_tensor() {
    let dir = tempfile::tempdir().unwrap();
    let (path, tensors) = model(dir.path());
    let mut reader = TensorReader::new(&GgufFile::open_windowed(&path).unwrap()).unwrap();
    let second = dir.path().join("m-00002-of-00002.gguf");
    let cut = std::fs::OpenOptions::new().write(true).open(&second).unwrap();
    cut.set_len(cut.metadata().unwrap().len() - 1).unwrap();
    let len = tensors[2].data.len() as u64;
    let e = reader.read("c", 0..len, &mut vec![0; read_room(len) as usize]).unwrap_err();
    assert!(e.to_string().starts_with(&format!("{}: tensor c: ", second.display())), "{e}");
}

/// A reader of [`model`] whose reads go past the system's file cache, and what the tensors hold.
/// `None`, with the skip counted, on a file system that gives no handle for such reads.
#[cfg(windows)]
fn uncached_reader(dir: &std::path::Path) -> Option<(TensorReader, Vec<TensorWrite>)> {
    let (path, tensors) = model(dir);
    if let Err(why) = crate::read_at::reopen_uncached(&File::open(&path).unwrap()) {
        crate::skip_test(&format!("this file system has no reads past the cache: {why}"));
        return None;
    }
    let reader = TensorReader::new(&GgufFile::open_windowed(path).unwrap()).unwrap();
    assert!(!reader.cached, "the file system gives the handle, and the reader does not use it");
    Some((reader, tensors))
}

/// Only a handle that goes past the cache refuses a read that is not of whole sectors, so this
/// fails when the reader's handle is an ordinary one, or when its own reads are not accepted.
#[cfg(windows)]
#[test]
fn a_reader_goes_past_the_systems_file_cache() {
    let dir = tempfile::tempdir().unwrap();
    let Some((mut reader, tensors)) = uncached_reader(dir.path()) else { return };
    let mut room = vec![0; read_room(12_000) as usize];
    let mut misaligned = None;
    let got = reader
        .read_by("a", 0..12_000, &mut room, |file, out, at| {
            misaligned = Some(read_at(file, &mut [0; 7], 1).map_err(|e| e.raw_os_error()));
            read_at(file, out, at)
        })
        .unwrap();
    assert_eq!(got, tensors[0].data.as_slice());
    assert_eq!(misaligned, Some(Err(Some(87))), "ERROR_INVALID_PARAMETER");
    assert!(!reader.cached, "a read of whole blocks was refused");
}

/// Where the system has reads past its cache: one refused just this once is made through the
/// cache, alone; one refused for good too, and so are the ones after it; a drive that fails is an error.
#[cfg(windows)]
#[test]
fn a_refused_read_goes_through_the_cache_from_then_on_and_a_failed_one_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let Some((mut reader, tensors)) = uncached_reader(dir.path()) else { return };
    let mut room = vec![0; read_room(12_000) as usize];

    for code in [1816, 1453, 1450, 3950] {
        room.fill(0xee);
        let got = reader.read_by("a", 0..12_000, &mut room, |_, _, _| Err(io::Error::from_raw_os_error(code))).unwrap();
        assert_eq!(got, tensors[0].data.as_slice(), "{code}");
        assert!(!reader.cached, "{code}");
    }

    let failed = reader.read_by("a", 0..12_000, &mut room, |_, _, _| Err(io::Error::from_raw_os_error(23)));
    assert!(matches!(failed, Err(GgufError::TensorRead { .. })));
    assert!(!reader.cached);

    let got = reader.read_by("a", 0..12_000, &mut room, |_, _, _| Err(io::Error::from_raw_os_error(87))).unwrap();
    assert_eq!(got, tensors[0].data.as_slice());
    assert!(reader.cached);
    let got = reader.read_by("a", 0..12_000, &mut room, |_, _, _| panic!("a second try past the cache")).unwrap();
    assert_eq!(got, tensors[0].data.as_slice());
}
