//! Reads a GGUF header's fields out of its bytes. Every count and length is a claim of the
//! file: none is trusted before the bytes behind it are there.

use std::collections::BTreeMap;

use crate::error::{length, refused, GgufError, Result};
use crate::header::{
    align_up, MetaValue, ModelHeader, TensorInfo, DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_MAX, GGUF_VERSION_MIN,
};
use crate::header_buf::MAX_HEADER_BYTES;
use crate::tensor_index::TensorIndex;
use crate::types::require_type;

/// How deep metadata arrays may nest (no supported model nests them at all): the parser
/// recurses into each, and a file must not choose how much stack that takes.
const MAX_ARRAY_DEPTH: usize = 4;
/// The most bytes a header's parsed values may add up to. A metadata value takes 32 bytes
/// (16 on wasm32) however few it has in the file, so a header under [`MAX_HEADER_BYTES`] of
/// one-byte values would take 4 GB (1 GB on wasm32). A vocabulary of 262,144 tokens with
/// twice as many merges takes about a tenth of this. It counts the sizes of the values: what
/// the allocator adds to each comes on top.
pub(crate) const MAX_PARSED_BYTES: usize = 4 * MAX_HEADER_BYTES;
/// The most dims a tensor has: the format's limit.
const MAX_DIMS: usize = 4;
/// The fewest bytes a tensor takes in the file: an empty name's length, no dims, type, offset.
const LEAST_TENSOR: usize = 24;

const VT_UINT8: u32 = 0;
const VT_INT8: u32 = 1;
const VT_UINT16: u32 = 2;
const VT_INT16: u32 = 3;
const VT_UINT32: u32 = 4;
const VT_INT32: u32 = 5;
const VT_FLOAT32: u32 = 6;
const VT_BOOL: u32 = 7;
const VT_STRING: u32 = 8;
const VT_ARRAY: u32 = 9;
const VT_UINT64: u32 = 10;
const VT_INT64: u32 = 11;
const VT_FLOAT64: u32 = 12;

/// The fewest bytes a value of type `ty` takes in the file: a string its length, an array its
/// item type and count.
fn least_bytes(ty: u32) -> Result<usize> {
    Ok(match ty {
        VT_UINT8 | VT_INT8 | VT_BOOL => 1,
        VT_UINT16 | VT_INT16 => 2,
        VT_UINT32 | VT_INT32 | VT_FLOAT32 => 4,
        VT_STRING | VT_UINT64 | VT_INT64 | VT_FLOAT64 => 8,
        VT_ARRAY => 12,
        other => return Err(GgufError::UnknownValueType(other)),
    })
}

/// Where the parse of a header is in its bytes.
pub(crate) struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    /// The most memory the parsed values may take, and what they have taken.
    limit: usize,
    taken: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(data: &'a [u8], limit: usize) -> Self {
        Self { data, pos: 0, limit, taken: 0 }
    }

    /// Count `n` values of `T` against the limit.
    fn charge<T>(&mut self, n: usize) -> Result<()> {
        self.taken = self.taken.saturating_add(n.saturating_mul(size_of::<T>()));
        if self.taken > self.limit {
            return Err(GgufError::HeaderTooLarge { limit: self.limit });
        }
        Ok(())
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(GgufError::Truncated);
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    /// A list of `n` items of `least` or more bytes of the file each. The count is only a
    /// claim, so room is made for no more of them than the bytes that are left could be, once
    /// that is charged. A list that is read to its end has exactly its room: none is copied to
    /// grow, and none is spare, for a vocabulary's lists stay for the model's life.
    fn list<T>(&mut self, n: usize, least: usize, mut item: impl FnMut(&mut Self) -> Result<T>) -> Result<Vec<T>> {
        let most = n.min(self.remaining() / least);
        self.charge::<T>(most)?;
        let mut items = Vec::new();
        items.try_reserve_exact(most).map_err(|e| refused(format_args!("a header's list of {most} items"), e))?;
        for _ in 0..n {
            items.push(item(self)?);
        }
        Ok(items)
    }

    fn string(&mut self) -> Result<String> {
        let len = length(self.u64()?)?;
        let bytes = self.take(len)?;
        // A replacement character takes at least as many bytes as the sequence it replaces.
        let too_large = || GgufError::HeaderTooLarge { limit: self.limit };
        if len > self.limit.saturating_sub(self.taken) {
            return Err(too_large());
        }
        let whole = std::str::from_utf8(bytes);
        // Charged before it is made, at the size it gets: it may be longer than its bytes.
        let size = match whole {
            Ok(text) => text.len(),
            Err(_) => lossy(bytes).try_fold(0usize, |n, part| n.checked_add(part.len())).ok_or_else(too_large)?,
        };
        self.charge::<u8>(size)?;
        let mut text = String::new();
        text.try_reserve_exact(size).map_err(|e| refused(format_args!("a header's text of {size} bytes"), e))?;
        match whole {
            Ok(whole) => text.push_str(whole),
            Err(_) => text.extend(lossy(bytes)),
        }
        Ok(text)
    }

    /// A value inside `depth` arrays.
    fn value(&mut self, ty: u32, depth: usize) -> Result<MetaValue> {
        Ok(match ty {
            VT_UINT8 => MetaValue::U8(self.u8()?),
            VT_INT8 => MetaValue::I8(self.i8()?),
            VT_UINT16 => MetaValue::U16(self.u16()?),
            VT_INT16 => MetaValue::I16(self.i16()?),
            VT_UINT32 => MetaValue::U32(self.u32()?),
            VT_INT32 => MetaValue::I32(self.i32()?),
            VT_FLOAT32 => MetaValue::F32(self.f32()?),
            VT_BOOL => MetaValue::Bool(self.u8()? != 0),
            VT_STRING => MetaValue::String(self.string()?),
            VT_ARRAY => {
                if depth == MAX_ARRAY_DEPTH {
                    return Err(GgufError::Corrupt(format!("metadata arrays nested over {MAX_ARRAY_DEPTH} deep")));
                }
                let elem = self.u32()?;
                let n = length(self.u64()?)?;
                MetaValue::Array(self.list(n, least_bytes(elem)?, |c| c.value(elem, depth + 1))?)
            }
            VT_UINT64 => MetaValue::U64(self.u64()?),
            VT_INT64 => MetaValue::I64(self.i64()?),
            VT_FLOAT64 => MetaValue::F64(self.f64()?),
            other => return Err(GgufError::UnknownValueType(other)),
        })
    }

    fn tensor(&mut self) -> Result<TensorInfo> {
        let name = self.string()?;
        let n_dims = self.u32()? as usize;
        if n_dims > MAX_DIMS {
            return Err(GgufError::Corrupt(format!("tensor {name} has {n_dims} dims, over {MAX_DIMS}")));
        }
        let dims = self.list(n_dims, size_of::<u64>(), Self::u64)?;
        let mut info = TensorInfo { name, dims, ggml_type: self.u32()?, offset: self.u64()? };
        require_type(info.ggml_type, &info.name)?;
        info.checked_elems()?;
        normalize(&mut info.dims);
        Ok(info)
    }

    pub(crate) fn parse(mut self) -> Result<ModelHeader> {
        let magic = self.take(4)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic);
        }
        let version = self.u32()?;
        if !(GGUF_VERSION_MIN..=GGUF_VERSION_MAX).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = length(self.u64()?)?;
        let kv_count = self.u64()?;

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            self.charge::<(String, MetaValue)>(1)?;
            let key = self.string()?;
            let ty = self.u32()?;
            let val = self.value(ty, 0)?;
            metadata.insert(key, val);
        }
        let tensors = self.list(tensor_count, LEAST_TENSOR, Self::tensor)?;

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetaValue::as_u64)
            .filter(|&a| a > 0)
            .unwrap_or(DEFAULT_ALIGNMENT);
        let tensor_data_offset = align_up(self.pos as u64, alignment);

        Ok(ModelHeader {
            version,
            alignment,
            metadata,
            tensors,
            tensor_data_offset,
            index: TensorIndex::default(),
        })
    }
}

/// The parts of the text `bytes` are read as, U+FFFD for what is none: together
/// [`String::from_utf8_lossy`].
fn lossy(bytes: &[u8]) -> impl Iterator<Item = &str> {
    bytes.utf8_chunks().flat_map(|c| [c.valid(), if c.invalid().is_empty() { "" } else { "\u{FFFD}" }])
}

/// Leave out the 1s at the end of `dims`, all but a first one, which a tensor without dims
/// (one value) gets. ggml's writer pads every tensor's dims to four with them, others write a
/// matrix of one row as `[n, 1]`: one tensor has one shape here, however its file says it.
fn normalize(dims: &mut Vec<u64>) {
    match dims.iter().rposition(|&d| d != 1) {
        Some(last) => dims.truncate(last + 1),
        None => *dims = vec![1],
    }
}
