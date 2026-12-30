use std::collections::BTreeMap;
use std::io::{ErrorKind, Read};
use std::path::Path;

use crate::error::{GgufError, Result};
use crate::header_buf::HeaderBuf;
use crate::header_cursor::{Cursor, MAX_PARSED_BYTES};
use crate::tensor_index::TensorIndex;
use crate::types::require_type;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_VERSION_MIN: u32 = 2;
pub const GGUF_VERSION_MAX: u32 = 3;
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// Bytes one HTTP range request fetches of a remote header (as many ranges as it needs).
pub const HEADER_HINT_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(v as u64),
            MetaValue::U16(v) => Some(v as u64),
            MetaValue::U32(v) => Some(v as u64),
            MetaValue::U64(v) => Some(v),
            MetaValue::I8(v) if v >= 0 => Some(v as u64),
            MetaValue::I16(v) if v >= 0 => Some(v as u64),
            MetaValue::I32(v) if v >= 0 => Some(v as u64),
            MetaValue::I64(v) if v >= 0 => Some(v as u64),
            MetaValue::Bool(v) => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            MetaValue::F32(v) => Some(v as f64),
            MetaValue::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }
    pub fn as_string_array(&self) -> Option<Vec<&str>> {
        match self {
            MetaValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(it.as_str()?);
                }
                Some(out)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Offset from the start of the tensor data region (already aligned).
    pub offset: u64,
}

impl TensorInfo {
    /// The product of the dims; `u64::MAX` when it overflows, which a parsed header never
    /// holds ([`Self::checked_elems`]).
    pub fn n_elems(&self) -> u64 {
        self.checked_elems().unwrap_or(u64::MAX)
    }

    pub(crate) fn checked_elems(&self) -> Result<u64> {
        let product = self.dims.iter().try_fold(1u64, |n, d| n.checked_mul(*d));
        product.ok_or_else(|| GgufError::Corrupt(format!("tensor {} has dims {:?}", self.name, self.dims)))
    }

    pub fn nbytes(&self) -> Result<u64> {
        let ty = require_type(self.ggml_type, &self.name)?;
        ty.bytes_for_elems(self.checked_elems()?).ok_or_else(|| GgufError::UnevenBlocks {
            tensor: self.name.clone(),
            ty: ty.name.to_string(),
            block_bytes: ty.block_bytes,
            len: self.n_elems() as usize,
        })
    }

    /// Where its bytes start and end in the file whose tensor data starts at `data_offset`.
    pub(crate) fn span_from(&self, data_offset: u64) -> Result<(u64, u64)> {
        let start = data_offset.checked_add(self.offset);
        let end = start.zip(Some(self.nbytes()?)).and_then(|(start, n)| start.checked_add(n));
        start.zip(end).ok_or_else(|| GgufError::Corrupt(format!("tensor {} is at offset {}", self.name, self.offset)))
    }
}

#[derive(Debug, Clone)]
pub struct ModelHeader {
    pub version: u32,
    pub alignment: u64,
    pub metadata: BTreeMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    /// Absolute file offset where tensor bytes begin.
    pub tensor_data_offset: u64,
    /// Finds `tensors` by name; `Default::default()` (none) in a header made by hand.
    pub index: TensorIndex,
}

impl ModelHeader {
    /// The header of the model at `path`; of all its parts, when that is the first of several
    /// ([`Self::with_parts`]).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let read = |file: &Path| -> Result<Self> { Self::from_reader(std::fs::File::open(file)?) };
        read(path)?.with_parts(path, read)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_within(bytes, MAX_PARSED_BYTES)
    }

    /// [`Self::from_bytes`] of a header whose parsed values may take `limit` bytes.
    pub(crate) fn from_bytes_within(bytes: &[u8], limit: usize) -> Result<Self> {
        Cursor::new(bytes, limit).parse()
    }

    /// Parse from a reader. Stops after the tensor-info table; does not pull weights.
    ///
    /// Reads in 32 KiB chunks and parses at growing sizes ([`HeaderBuf`]), so `bfi fit`
    /// can size a file from its first bytes without mapping the tensors.
    pub fn from_reader(mut r: impl Read) -> Result<Self> {
        let mut head = HeaderBuf::default();
        let mut tmp = [0u8; 32 * 1024];
        loop {
            let n = match r.read(&mut tmp) {
                Ok(n) => n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            };
            let header = if n == 0 { head.flush()? } else { head.push(&tmp[..n])? };
            match header {
                Some(header) => return Ok(header),
                None if n == 0 => return Err(GgufError::Truncated),
                None => {}
            }
        }
    }

    pub fn architecture(&self) -> Option<&str> {
        self.metadata.get("general.architecture").and_then(MetaValue::as_str)
    }

    pub fn name(&self) -> Option<&str> {
        self.metadata
            .get("general.name")
            .and_then(MetaValue::as_str)
            .or_else(|| self.metadata.get("general.basename").and_then(MetaValue::as_str))
    }

    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(MetaValue::as_u64)
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.metadata.get(key).and_then(MetaValue::as_f64)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(MetaValue::as_str)
    }

    /// `<arch>.<field>` as the file writes it, of any type.
    pub fn arch_value(&self, field: &str) -> Option<&MetaValue> {
        let arch = self.architecture()?;
        self.get(&format!("{arch}.{field}"))
    }

    pub fn arch_u64(&self, field: &str) -> Option<u64> {
        self.arch_value(field).and_then(MetaValue::as_u64)
    }

    pub fn arch_f64(&self, field: &str) -> Option<f64> {
        self.arch_value(field).and_then(MetaValue::as_f64)
    }

    /// Bytes of each tensor, in file order. Unknown types error with name + id.
    pub fn bytes_by_tensor(&self) -> Result<Vec<(String, u64)>> {
        let mut out = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let _ = require_type(t.ggml_type, &t.name)?;
            out.push((t.name.clone(), t.nbytes()?));
        }
        Ok(out)
    }

    pub fn weight_bytes(&self) -> Result<u64> {
        let total = self.bytes_by_tensor()?.into_iter().try_fold(0u64, |sum, (_, n)| sum.checked_add(n));
        total.ok_or_else(|| GgufError::Corrupt("the tensors' sizes do not add up in 64 bits".into()))
    }

    /// Where `tensor`'s bytes start and end in the one file this header was read from.
    pub(crate) fn span(&self, tensor: &TensorInfo) -> Result<(u64, u64)> {
        tensor.span_from(self.tensor_data_offset)
    }

    /// The first tensor named `name`; without a scan in the header a [`crate::GgufFile`] or a
    /// [`crate::TensorStream`] lends out ([`TensorIndex`]).
    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.find_tensor(name).ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }
}

pub fn align_up(n: u64, align: u64) -> u64 {
    if align == 0 {
        n
    } else {
        n.div_ceil(align) * align
    }
}
