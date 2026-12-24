//! The safetensors container PEFT writes `adapter_model.safetensors` in: an 8-byte LE
//! header length, a JSON header (`name → {dtype, shape, data_offsets}`, plus an optional
//! `__metadata__`), then the tensor bytes. Read-only, F32 / F16 / BF16 (what PEFT saves).

use std::collections::BTreeMap;

use serde_json::Value;

use super::LoraError;

/// One tensor, widened to f32, row-major as stored.
#[derive(Debug, Clone, PartialEq)]
pub struct StTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Every tensor in `bytes`, by name.
pub fn read_tensors(bytes: &[u8]) -> Result<BTreeMap<String, StTensor>, LoraError> {
    let bad = |m: String| LoraError::Malformed(format!("adapter_model.safetensors: {m}"));
    let len_bytes: [u8; 8] = bytes.get(..8).and_then(|b| b.try_into().ok()).ok_or_else(|| bad("shorter than its header length".into()))?;
    let header_len = usize::try_from(u64::from_le_bytes(len_bytes)).map_err(|_| bad("header length overflows".into()))?;
    let body_start = 8usize.checked_add(header_len).filter(|end| *end <= bytes.len()).ok_or_else(|| bad("header runs past the file".into()))?;
    let header: Value = serde_json::from_slice(&bytes[8..body_start]).map_err(|e| bad(format!("header JSON: {e}")))?;
    let entries = header.as_object().ok_or_else(|| bad("header is not an object".into()))?;
    let body = &bytes[body_start..];
    let mut out = BTreeMap::new();
    for (name, entry) in entries {
        if name == "__metadata__" {
            continue;
        }
        out.insert(name.clone(), read_entry(name, entry, body).map_err(bad)?);
    }
    Ok(out)
}

fn read_entry(name: &str, entry: &Value, body: &[u8]) -> Result<StTensor, String> {
    let dtype = entry.get("dtype").and_then(Value::as_str).ok_or_else(|| format!("{name}: no dtype"))?;
    let shape: Vec<usize> = entry
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{name}: no shape"))?
        .iter()
        .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()).ok_or_else(|| format!("{name}: shape holds a non-integer")))
        .collect::<Result<_, _>>()?;
    let offsets = entry.get("data_offsets").and_then(Value::as_array).ok_or_else(|| format!("{name}: no data_offsets"))?;
    let offset = |v: &Value| v.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| format!("{name}: bad data_offsets"));
    let (start, end) = match offsets.as_slice() {
        [s, e] => (offset(s)?, offset(e)?),
        _ => return Err(format!("{name}: data_offsets is not [start, end]")),
    };
    if start > end || end > body.len() {
        return Err(format!("{name}: data_offsets {start}..{end} outside the {} data bytes", body.len()));
    }
    let raw = &body[start..end];
    let width = match dtype {
        "F32" => 4,
        "F16" | "BF16" => 2,
        other => return Err(format!("{name}: dtype {other} (F32, F16 or BF16 only)")),
    };
    let (elems, want_bytes) = byte_len(&shape, width).ok_or_else(|| format!("{name}: shape {shape:?} overflows"))?;
    if raw.len() != want_bytes {
        return Err(format!("{name}: {} bytes for {elems} {dtype} values", raw.len()));
    }
    let data = match dtype {
        "F32" => bfi_gguf::f32s_from_le(raw),
        "F16" => raw.chunks_exact(2).map(|c| bfi_gguf::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        _ => raw.chunks_exact(2).map(|c| bfi_gguf::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
    };
    Ok(StTensor { shape, data })
}

/// A tensor of `shape` at `width` bytes a value: its element count and byte length, or
/// `None` when either overflows `usize` (a hostile header, never a real adapter).
fn byte_len(shape: &[usize], width: usize) -> Option<(usize, usize)> {
    let elems = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))?;
    Some((elems, elems.checked_mul(width)?))
}

/// Encode `tensors` as F32 safetensors — the inverse of [`read_tensors`], for fixtures and
/// for hosts that build an adapter in memory.
pub fn write_f32_tensors(tensors: &[(&str, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, shape, data) in tensors {
        let end = offset + data.len() * 4;
        header.insert(
            (*name).to_string(),
            serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [offset, end] }),
        );
        offset = end;
    }
    let header = serde_json::to_vec(&Value::Object(header)).expect("a JSON map serialises");
    let mut out = Vec::with_capacity(8 + header.len() + offset);
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(&header);
    for (_, _, data) in tensors {
        for v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}
