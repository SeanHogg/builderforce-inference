//! GGUF weights onto a backend and their shape checks: the one copy every
//! architecture's loader (`qwen3`, `qwen35`, the streaming `qwen3`) uses.

use std::borrow::Cow;

use anyhow::{anyhow, bail, ensure, Context};
#[cfg(not(target_arch = "wasm32"))]
use bfi_core::Storage;
use bfi_core::{for_each_chunk_at_load, zeroed_vec, Backend, DType, Tensor};
use bfi_gguf::{GgmlType, GgufFile, ModelHeader, TensorInfo};

use crate::arch::{architecture_for, Architecture};
use crate::lora::LoraAdapter;
use crate::tutil;

/// The packed matrices of one file its model only reads by row, which go to the backend
/// through [`Backend::upload_table`]: the choice the file load and the streamed one share.
#[derive(Clone, Copy)]
pub(crate) struct Tables {
    arch: Option<&'static dyn Architecture>,
    /// The file has an output head of its own.
    untied: bool,
}

impl Tables {
    pub(crate) fn of(h: &ModelHeader) -> Self {
        let arch = h.architecture().and_then(architecture_for);
        Self { arch, untied: h.tensor("output.weight").is_ok() }
    }

    /// A token embedding that is not the output head too, or a tensor its architecture's
    /// loader splits into the weights it multiplies by.
    pub(crate) fn has(&self, name: &str) -> bool {
        (name == "token_embd.weight" && self.untied) || self.arch.is_some_and(|a| a.splits(name))
    }

    /// Place a borrowed file slice or an owned streamed tensor, preserving table layout.
    pub(crate) fn place(
        &self,
        backend: &dyn Backend,
        name: &str,
        ggml_type: u32,
        dims: &[u64],
        bytes: Cow<'_, [u8]>,
        adapter: Option<&LoraAdapter>,
    ) -> anyhow::Result<Tensor> {
        place_weight(backend, name, ggml_type, dims, bytes, adapter, self.has(name))
    }
}

/// Where a file loader's weights come from: the GGUF, and the LoRA adapter merged into
/// them as they are placed (none for a plain load).
#[derive(Clone, Copy)]
pub(crate) struct WeightSource<'a> {
    pub(crate) file: &'a GgufFile,
    pub(crate) adapter: Option<&'a LoraAdapter>,
    tables: Tables,
}

impl<'a> WeightSource<'a> {
    pub(crate) fn new(file: &'a GgufFile, adapter: Option<&'a LoraAdapter>) -> Self {
        Self { file, adapter, tables: Tables::of(file.header()) }
    }

    pub(crate) fn header(&self) -> &'a ModelHeader {
        self.file.header()
    }

    /// Tensor `name` onto `backend` ([`Tables::place`], with the adapter).
    pub(crate) fn load(&self, backend: &dyn Backend, name: &str) -> anyhow::Result<Tensor> {
        let info = self
            .file
            .tensor_info(name)
            .with_context(|| format!("missing tensor {name}"))?;
        self.file.with_tensor_bytes(name, |bytes| {
            self.tables.place(backend, name, info.ggml_type, &info.dims, bytes.into(), self.adapter)
        })?
    }

    /// [`Self::load`], or `None` for a tensor the file does not carry.
    pub(crate) fn optional(&self, backend: &dyn Backend, name: &str) -> anyhow::Result<Option<Tensor>> {
        self.header().tensor(name).is_ok().then(|| self.load(backend, name)).transpose()
    }

    /// Each matrix of a [`stacked_info`] tensor placed as a weight of its own, without the
    /// adapter. The file's bytes are read in place: no second copy of the whole tensor is made.
    pub(crate) fn load_stacked(&self, backend: &dyn Backend, name: &str, dims: [usize; 3]) -> anyhow::Result<Vec<Tensor>> {
        let info = stacked_info(self.header(), name, dims)?;
        self.file.with_tensor_bytes(name, |bytes| place_stacked(backend, name, info.ggml_type, dims, bytes))?
    }
}

/// The entry in `header` of tensor `name`, which must be `n` matrices from `n_in` to `n_out`
/// stored one after another.
pub(crate) fn stacked_info<'a>(header: &'a ModelHeader, name: &str, [n_in, n_out, n]: [usize; 3]) -> anyhow::Result<&'a TensorInfo> {
    let info = header.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    let want = [n_in as u64, n_out as u64, n as u64];
    // A header leaves out the 1s at the end of a tensor's dims.
    let dims = [0, 1, 2].map(|i| info.dims.get(i).copied().unwrap_or(1));
    ensure!(
        dims == want && info.dims.len() <= want.len(),
        "{name} shape {:?} != expected [{n}, {n_out}, {n_in}]",
        tutil::logical_shape(&info.dims)
    );
    Ok(info)
}

/// Each matrix in the `bytes` of a [`stacked_info`] tensor, placed as a weight of its own.
pub(crate) fn place_stacked(
    backend: &dyn Backend,
    name: &str,
    ggml_type: u32,
    [n_in, n_out, n]: [usize; 3],
    bytes: &[u8],
) -> anyhow::Result<Vec<Tensor>> {
    ensure!(!bytes.is_empty() && bytes.len().is_multiple_of(n), "{name}: {} bytes are not {n} matrices", bytes.len());
    let dims = [n_in as u64, n_out as u64];
    let place = |(i, part): (usize, &[u8])| {
        place_weight(backend, name, ggml_type, &dims, part.into(), None, false).with_context(|| format!("{name}, matrix {i}"))
    };
    bytes.chunks_exact(bytes.len() / n).enumerate().map(place).collect()
}

/// Tensor `name` of `file` onto `backend`, no adapter ([`WeightSource::load`]).
#[cfg(test)]
pub(crate) fn load_weight(file: &GgufFile, backend: &dyn Backend, name: &str) -> anyhow::Result<Tensor> {
    WeightSource::new(file, None).load(backend, name)
}

/// One GGUF tensor onto `backend`: F32 as is, a 1-D vector (a norm) widened to F32 (the
/// kernels read norms as F32), any other matrix uploaded PACKED (`Q1_0` stays 18 bytes
/// per 128 weights). Every loader goes through [`place_weight`]; this is it with no adapter.
#[cfg(test)]
pub(crate) fn weight_from_bytes(
    backend: &dyn Backend,
    name: &str,
    ggml_type: u32,
    dims: &[u64],
    bytes: &[u8],
) -> anyhow::Result<Tensor> {
    adapted_weight(backend, name, ggml_type, dims, bytes, None)
}

#[cfg(test)]
pub(crate) fn adapted_weight(
    backend: &dyn Backend,
    name: &str,
    ggml_type: u32,
    dims: &[u64],
    bytes: &[u8],
    adapter: Option<&LoraAdapter>,
) -> anyhow::Result<Tensor> {
    place_weight(backend, name, ggml_type, dims, bytes.into(), adapter, false)
}

/// One GGUF tensor onto `backend` — the one seam the file loaders and the streaming one
/// share. F32 as is, a 1-D vector widened to F32, any other matrix uploaded packed, as the
/// type it is held as ([`placed_type`]). A tensor `adapter` targets is dequantized, merged
/// (`W += scale · B @ A`) and uploaded as F32 instead (see `crate::lora` for the memory cost);
/// every other tensor, and a target whose delta is exactly zero, is placed exactly as without
/// an adapter.
fn place_weight(
    backend: &dyn Backend,
    name: &str,
    ggml_type: u32,
    dims: &[u64],
    bytes: Cow<'_, [u8]>,
    adapter: Option<&LoraAdapter>,
    table: bool,
) -> anyhow::Result<Tensor> {
    let shape = tutil::logical_shape(dims);
    if let Some(data) = adapter.map(|a| merged_values(name, ggml_type, dims, &bytes, a)).transpose()?.flatten() {
        return backend.upload_f32_vec(&shape, data);
    }
    if tutil::is_f32(ggml_type) || dims.len() <= 1 {
        return backend.upload_f32_vec(&shape, dequantized(name, ggml_type, &shape, &bytes)?);
    }
    let (ty, dtype) = placed_type(name, ggml_type)?;
    match (table, held_blocks(ty, bytes).with_context(|| format!("placing {name}"))?) {
        (true, Cow::Owned(v)) => backend.upload_table_vec(&shape, dtype, v),
        (false, Cow::Owned(v)) => backend.upload_quant_vec(&shape, dtype, v),
        (true, Cow::Borrowed(b)) => backend.upload_table(&shape, dtype, b),
        (false, Cow::Borrowed(b)) => backend.upload_quant(&shape, dtype, b),
    }
}

/// The type of tensor `name` in the file, and the one a matrix of it is placed as.
pub(crate) fn placed_type(name: &str, ggml_type: u32) -> anyhow::Result<(&'static GgmlType, DType)> {
    let placed = bfi_gguf::lookup_type(ggml_type).and_then(|ty| Some((ty, DType::from_ggml(ty.held().id)?)));
    placed.ok_or_else(|| anyhow!("unsupported ggml type {ggml_type} for tensor {name}"))
}

/// A matrix's `bytes` of type `ty` as the type it is held as ([`GgmlType::held`]): the same
/// bytes, unless that is another.
pub(crate) fn held_blocks<'a>(ty: &'static GgmlType, bytes: Cow<'a, [u8]>) -> anyhow::Result<Cow<'a, [u8]>> {
    let Some(len) = converted_len(ty, &bytes)? else { return Ok(bytes) };
    let mut out: Vec<u8> = zeroed_vec(len)?;
    convert(ty, &bytes, &mut out);
    Ok(out.into())
}

/// What `bytes` of type `ty` take as another type; `None` when they are held as they are.
fn converted_len(ty: &'static GgmlType, bytes: &[u8]) -> anyhow::Result<Option<usize>> {
    let held = ty.held();
    Ok(if held.id == ty.id { None } else { Some(ty.whole_blocks(bytes)? * held.block_bytes) })
}

/// Rewrite `bytes` of type `ty` as the type it is held as, all of `out` ([`converted_len`]).
fn convert(ty: &'static GgmlType, bytes: &[u8], out: &mut [u8]) {
    /// Blocks one thread rewrites at a time.
    const TASK: usize = 4096;
    let held = ty.held();
    for_each_chunk_at_load(out, TASK * held.block_bytes, |task, out| {
        let start = task * TASK * ty.block_bytes;
        let len = out.len() / held.block_bytes * ty.block_bytes;
        ty.convert_held(&bytes[start..start + len], out).expect("whole blocks into room for them");
    });
}

/// One matrix of a [`stacked_info`] tensor, as [`place_stacked`] places it, for a caller that
/// places many: into the memory of `spare`, a weight nobody uses, where that fits. A type that is
/// held as another is converted in `converted`, which has room for it.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn place_matrix_in(
    backend: &dyn Backend,
    name: &str,
    ggml_type: u32,
    dims: [u64; 2],
    bytes: &[u8],
    spare: Option<Tensor>,
    converted: &mut [u8],
) -> anyhow::Result<Tensor> {
    let shape = tutil::logical_shape(&dims);
    if tutil::is_f32(ggml_type) {
        let spare = match spare.map(|spare| spare.storage) {
            Some(Storage::F32(values)) => values,
            _ => Vec::new(),
        };
        return backend.upload_f32_vec(&shape, tutil::f32_from_le_bytes_in(spare, bytes)?);
    }
    let (ty, dtype) = placed_type(name, ggml_type)?;
    let bytes: &[u8] = match converted_len(ty, bytes)? {
        Some(len) => {
            let out = converted.get_mut(..len).with_context(|| format!("{name}: no room to convert {len} bytes"))?;
            convert(ty, bytes, out);
            out
        }
        None => bytes,
    };
    backend.upload_quant_in(spare, &shape, dtype, bytes)
}

/// The one CPU merge: tensor `name`'s values dequantized with `adapter`'s delta added
/// (`W += scale · B @ A`), or `None` when the adapter does not change it (not a target,
/// or a delta that is exactly zero). [`place_weight`] uploads the result; the GPU path
/// (`crate::lora::StreamMerge::resident`) converts it for its upload.
pub(crate) fn merged_values(
    name: &str,
    ggml_type: u32,
    dims: &[u64],
    bytes: &[u8],
    adapter: &LoraAdapter,
) -> anyhow::Result<Option<Vec<f32>>> {
    let Some(pair) = adapter.delta_for(name) else {
        return Ok(None);
    };
    if let Some(ty) = bfi_gguf::lookup_type(ggml_type).filter(|ty| ty.block_elems > 1) {
        if let Some(data) = pair.merge_packed(ty, bytes, adapter.scale()) {
            return Ok(Some(data));
        }
    }
    let mut data = dequantized(name, ggml_type, &tutil::logical_shape(dims), bytes)?;
    pair.merge_into(&mut data, adapter.scale());
    Ok(Some(data))
}

/// The tensor's values as f32, whatever its GGUF type.
fn dequantized(name: &str, ggml_type: u32, shape: &[usize], bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
    if tutil::is_f32(ggml_type) {
        return tutil::f32_from_le_bytes(bytes);
    }
    let ty = bfi_gguf::require_type(ggml_type, name)?;
    let mut data: Vec<f32> = zeroed_vec(shape.iter().product())?;
    bfi_gguf::dequant_tensor(ty, bytes, &mut data).with_context(|| format!("dequant {name}"))?;
    Ok(data)
}

/// `w` is a `[n_out, n_in]` matrix (any leading dims folded into `n_out`), or `[n_in]` for one
/// row: a file's header does not tell the two apart.
pub(crate) fn check_in_out(
    w: &Tensor,
    n_in: usize,
    n_out: usize,
    layer: usize,
    name: &str,
) -> anyhow::Result<()> {
    let got_in = last_dim(w);
    ensure!(
        got_in == n_in && n_in > 0 && w.n_elems() / n_in == n_out,
        "blk.{layer}.{name} shape {:?} != expected in={n_in} out={n_out}",
        w.shape
    );
    Ok(())
}

/// The last dimension of `t` (0 for a scalar).
pub(crate) fn last_dim(t: &Tensor) -> usize {
    t.shape.last().copied().unwrap_or(0)
}

/// Refuse a file with a bias this architecture's forward pass does not add, rather than
/// ignore it and give wrong logits (llama.cpp adds `attn_q.bias`, `output.bias`, … when
/// present). `applied` names those it reads, or never runs.
pub(crate) fn refuse_biases(h: &ModelHeader, arch: &str, applied: impl Fn(&str) -> bool) -> anyhow::Result<()> {
    match h.tensors.iter().find(|t| t.name.ends_with(".bias") && !applied(&t.name)) {
        Some(t) => bail!("{arch}: tensor {} (a bias) is not supported yet", t.name),
        None => Ok(()),
    }
}

/// `{arch}.{field}` as a usize, or an error naming the missing key.
pub(crate) fn arch_usize(h: &ModelHeader, arch: &str, field: &str) -> anyhow::Result<usize> {
    h.arch_u64(field)
        .map(|v| v as usize)
        .ok_or_else(|| anyhow!("missing GGUF metadata {arch}.{field}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_core::CpuBackend;
    use bfi_gguf::{lookup_type, synthetic_blocks, TYPE_Q8_0};

    #[test]
    fn regression_a_1d_quantized_tensor_is_widened_to_f32_for_every_loader() {
        // regression: qwen35 had its own `load_weight`, which uploaded a 1-D non-F32
        // tensor (a norm) packed although the kernels read norms as F32; qwen3 widened
        // it. Both loaders and the streaming one now share `weight_from_bytes`.
        let ty = lookup_type(TYPE_Q8_0).unwrap();
        let bytes = synthetic_blocks(TYPE_Q8_0, 2, 7).unwrap();
        let norm = weight_from_bytes(&CpuBackend, "blk.0.attn_norm.weight", TYPE_Q8_0, &[64], &bytes).unwrap();
        assert_eq!((norm.dtype, norm.shape.clone()), (DType::F32, vec![64]));
        let mut want = vec![0.0f32; 64];
        bfi_gguf::dequant_tensor(ty, &bytes, &mut want).unwrap();
        assert_eq!(norm.as_f32().unwrap(), &want[..]);
        let matrix = weight_from_bytes(&CpuBackend, "blk.0.attn_q.weight", TYPE_Q8_0, &[32, 2], &bytes).unwrap();
        assert_eq!((matrix.dtype, matrix.shape.clone()), (DType::Q8_0, vec![2, 32]), "a matrix stays packed");
    }

    #[test]
    fn regression_a_matrix_with_no_inputs_is_refused_not_divided_by() {
        // regression: the outputs were counted by dividing by the file's own input width
        // before it was checked, so a zero-width matrix panicked the load.
        let check = |shape: Vec<usize>, n_in, n_out| check_in_out(&tutil::zeros_f32(shape), n_in, n_out, 0, "attn_q");
        assert!(check(vec![4, 0], 8, 4).is_err());
        assert!(check(vec![4, 0], 0, 4).is_err());
        assert!(check(vec![4, 8], 8, 2).is_err());
        check(vec![2, 2, 8], 8, 4).unwrap();
    }
}
