//! One header from the headers of a model's parts, as `llama-gguf-split` writes them: the
//! first has all the metadata, every one has the three `split.*` keys and its own tensors.
//! The keys, their types and what is refused are llama.cpp's (`gguf-split.cpp`,
//! `llama-model-loader.cpp`).

use std::collections::HashSet;
use std::io::ErrorKind;
use std::path::Path;

use crate::error::{GgufError, Result};
use crate::header::{MetaValue, ModelHeader, TensorInfo};
use crate::header_cursor::MAX_PARSED_BYTES;
use crate::parsed_size::tensors_bytes;
use crate::part_name::PartName;
use crate::tensor_index::TensorIndex;

/// Which part a file is, counted from 0 (its name counts from 1). A `u16`.
const SPLIT_NO: &str = "split.no";
/// How many files the model has. A `u16`; absent, 0 or 1 in a model of one file.
const SPLIT_COUNT: &str = "split.count";
/// How many tensors all the files have together. An `i32`.
const SPLIT_TENSORS: &str = "split.tensors.count";

/// The keys of part `no` (from 0) of `count` files that have `tensors` tensors together.
pub(crate) fn split_keys(no: u16, count: u16, tensors: i32) -> [(String, MetaValue); 3] {
    [
        (SPLIT_NO.into(), MetaValue::U16(no)),
        (SPLIT_COUNT.into(), MetaValue::U16(count)),
        (SPLIT_TENSORS.into(), MetaValue::I32(tensors)),
    ]
}

impl ModelHeader {
    /// The header of the whole model whose file at `path` has this one. A model of one file is
    /// returned as it is, and nothing is read. For a model in several parts this must be the
    /// first's; `read` is given the path of each other part, and their tensors follow this
    /// header's own, in the order of the parts. Every refusal names the file it is about.
    ///
    /// The metadata, the alignment and `tensor_data_offset` stay the first part's: where a
    /// tensor of another part is, only [`crate::GgufFile`] knows.
    ///
    /// What is held of all the parts together may take what the header of one file may, and no
    /// part is read once there are more tensors than the first says: how many files there are
    /// is the file's claim too. A later part's metadata counts only while that part is read, so
    /// each of them may repeat the vocabulary.
    pub fn with_parts(self, path: &Path, read: impl FnMut(&Path) -> Result<Self>) -> Result<Self> {
        self.with_parts_within(MAX_PARSED_BYTES, path, read)
    }

    /// How many files the model has by its header; or why that cannot be told.
    pub(crate) fn file_count(&self) -> std::result::Result<u16, String> {
        Ok(u16_key(self, SPLIT_COUNT)?.unwrap_or(1).max(1))
    }

    /// [`Self::with_parts`] of headers that may take `limit` bytes together.
    pub(crate) fn with_parts_within(
        mut self,
        limit: usize,
        path: &Path,
        mut read: impl FnMut(&Path) -> Result<Self>,
    ) -> Result<Self> {
        let count = self.file_count().map_err(|why| refused(path, why))?;
        if count == 1 {
            return Ok(self);
        }
        let total = opened_by(&self, path, count).map_err(|why| refused(path, why))?;
        let named = PartName::of(path).filter(|name| name.no() == 1 && name.count() == count).ok_or_else(|| {
            refused(path, format!("the first of {count} files must be named <name>-00001-of-{count:05}.gguf, or the others are not found"))
        })?;

        let mut names = HashSet::new();
        let mut taken = self.parsed_bytes();
        check_room(self.tensors.len(), total, taken, limit).map_err(|why| refused(path, why))?;
        add_names(&mut names, &self.tensors).map_err(|why| refused(path, why))?;
        for (no, file) in (0..count).zip(named.files_beside(path)).skip(1) {
            let part = read(&file).map_err(|e| refused(&file, unread(&e, no, count)))?;
            check_part(&self, &part, [no, count], total).map_err(|why| refused(&file, why))?;
            // The whole of the part is held now; past this turn, only its tensors are.
            let with_part = taken.saturating_add(part.parsed_bytes());
            check_room(self.tensors.len() + part.tensors.len(), total, with_part, limit).map_err(|why| refused(&file, why))?;
            taken = taken.saturating_add(tensors_bytes(&part.tensors));
            add_names(&mut names, &part.tensors).map_err(|why| refused(&file, why))?;
            self.tensors.extend(part.tensors);
        }
        let found = self.tensors.len();
        if u64::try_from(total) != Ok(found as u64) {
            return Err(refused(path, format!("the model has {total} tensors by its {SPLIT_TENSORS}, and its {count} files have {found}")));
        }
        self.index = TensorIndex::default();
        Ok(self)
    }
}

fn refused(file: &Path, why: String) -> GgufError {
    GgufError::Part { file: file.display().to_string(), why }
}

/// Whether the model may be opened by the file with `header`, which has `count` parts: only by
/// the first. How many tensors that says there are.
fn opened_by(header: &ModelHeader, path: &Path, count: u16) -> std::result::Result<i32, String> {
    let no = u16_key(header, SPLIT_NO)?.ok_or_else(|| missing(SPLIT_NO))?;
    if no > 0 {
        let first = PartName::of(path).map_or_else(|| "the first one".to_string(), |name| name.with_no(1));
        return Err(format!("it is part {} of a model in {count} files; open {first}", u32::from(no) + 1));
    }
    i32_key(header, SPLIT_TENSORS)?.ok_or_else(|| missing(SPLIT_TENSORS))
}

/// Why part `no` (from 0) was not read.
fn unread(e: &GgufError, no: u16, count: u16) -> String {
    match e {
        GgufError::Io(e) if e.kind() == ErrorKind::NotFound => format!("part {} of the model's {count} files is missing", u32::from(no) + 1),
        e => e.to_string(),
    }
}

/// Whether `part` is part `no` (from 0) of the `count` files of `first`'s model, which has
/// `total` tensors. As in llama.cpp, a part must say which one it is; the rest it may leave out.
fn check_part(first: &ModelHeader, part: &ModelHeader, [no, count]: [u16; 2], total: i32) -> std::result::Result<(), String> {
    let own_no = u16_key(part, SPLIT_NO)?.ok_or_else(|| missing(SPLIT_NO))?;
    if own_no != no {
        return Err(format!("it is part {}, and by its name part {}", u32::from(own_no) + 1, u32::from(no) + 1));
    }
    if let Some(other) = u16_key(part, SPLIT_COUNT)?.filter(|other| *other != count) {
        return Err(format!("it is a part of a model in {other} files, not in {count}"));
    }
    if let Some(other) = i32_key(part, SPLIT_TENSORS)?.filter(|other| *other != total) {
        return Err(format!("it is a part of another model, of {other} tensors and not {total}"));
    }
    match part.architecture() {
        Some(other) if first.architecture() != Some(other) => Err(format!("it is a part of another model, of architecture {other}")),
        _ => Ok(()),
    }
}

/// Whether the files read so far may be a model's: `found` tensors of at most `total`, in
/// headers that take `taken` bytes of at most `limit`.
fn check_room(found: usize, total: i32, taken: usize, limit: usize) -> std::result::Result<(), String> {
    if found as i64 > i64::from(total) {
        return Err(format!("the model has {total} tensors by its {SPLIT_TENSORS}, and its files up to this one have {found}"));
    }
    if taken > limit {
        return Err(format!("the headers of the model's files up to this one take more than {limit} bytes"));
    }
    Ok(())
}

/// Add the names of a file's `tensors` to those of the files before it.
fn add_names(names: &mut HashSet<String>, tensors: &[TensorInfo]) -> std::result::Result<(), String> {
    match tensors.iter().find(|tensor| !names.insert(tensor.name.clone())) {
        Some(twice) => Err(format!("the model has the tensor {} twice", twice.name)),
        None => Ok(()),
    }
}

fn missing(key: &str) -> String {
    format!("it has no {key}")
}

/// The value of `key`, when the header has it; one of another type is refused, as llama.cpp does.
fn typed<T>(header: &ModelHeader, key: &str, read: fn(&MetaValue) -> Option<T>) -> std::result::Result<Option<T>, String> {
    let Some(value) = header.get(key) else { return Ok(None) };
    read(value).map(Some).ok_or_else(|| format!("its {key} has the wrong type"))
}

fn u16_key(header: &ModelHeader, key: &str) -> std::result::Result<Option<u16>, String> {
    typed(header, key, |value| if let MetaValue::U16(n) = value { Some(*n) } else { None })
}

fn i32_key(header: &ModelHeader, key: &str) -> std::result::Result<Option<i32>, String> {
    typed(header, key, |value| if let MetaValue::I32(n) = value { Some(*n) } else { None })
}
