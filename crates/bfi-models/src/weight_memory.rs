//! What a model's weights take in memory, from its header alone. It is more than their bytes in
//! the file where a type is held as another ([`bfi_gguf::GgmlType::held`]) or a load widens a
//! part of a tensor ([`crate::Architecture::widened_bytes`]).

use anyhow::Context;
use bfi_gguf::{require_type, ModelHeader, TensorInfo};

use crate::architecture_for;

/// The bytes the weights of the model `header` describes take in memory. A LoRA adapter's are
/// not among them ([`crate::LoraAdapter::extra_bytes`]), nor are the tensors its load leaves in
/// the file ([`crate::Architecture::leaves_out`]).
pub fn weight_memory(header: &ModelHeader) -> anyhow::Result<u64> {
    let arch = header.architecture().and_then(architecture_for);
    let widened = arch.map_or(Ok(0), |arch| arch.widened_bytes(header))?;
    let loaded = |info: &&TensorInfo| !arch.is_some_and(|arch| arch.leaves_out(header, &info.name));
    header.tensors.iter().filter(loaded).try_fold(widened, |sum, info| {
        sum.checked_add(held_bytes(info)?).context("the tensors' sizes do not add up in 64 bits")
    })
}

/// The bytes tensor `info` takes in memory by its type and dims: a vector is F32, a matrix the
/// type it is held as.
pub(crate) fn held_bytes(info: &TensorInfo) -> anyhow::Result<u64> {
    let ty = require_type(info.ggml_type, &info.name)?;
    let blocks = info.nbytes()? / ty.block_bytes as u64;
    let block_bytes = if info.dims.len() <= 1 { 4 * ty.block_elems } else { ty.held().block_bytes };
    blocks.checked_mul(block_bytes as u64).with_context(|| format!("tensor {} does not fit 64 bits", info.name))
}

#[cfg(test)]
mod tests {
    use bfi_gguf::{lookup_type, TYPES, TYPE_F32, TYPE_Q5_0, TYPE_Q8_0};

    use super::*;

    fn info(ggml_type: u32, dims: &[u64]) -> TensorInfo {
        TensorInfo { name: "blk.0.ffn_down.weight".into(), dims: dims.to_vec(), ggml_type, offset: 0 }
    }

    #[test]
    fn a_matrix_takes_its_files_bytes_unless_its_type_is_held_as_another() {
        for ty in TYPES.iter().filter(|ty| ty.id != TYPE_Q5_0) {
            let info = info(ty.id, &[256, 3]);
            assert_eq!(held_bytes(&info).unwrap(), info.nbytes().unwrap(), "{}", ty.name);
        }
        let [q5, q8] = [TYPE_Q5_0, TYPE_Q8_0].map(|id| info(id, &[1408, 2048, 64]));
        assert_eq!(held_bytes(&q5).unwrap(), q8.nbytes().unwrap());
        assert_eq!((q5.nbytes().unwrap(), q8.nbytes().unwrap()), (126_877_696, 196_083_712));
    }

    #[test]
    fn a_vector_is_f32_in_memory() {
        for id in [TYPE_F32, TYPE_Q5_0, TYPE_Q8_0] {
            assert_eq!(held_bytes(&info(id, &[256])).unwrap(), 1024, "{}", lookup_type(id).unwrap().name);
        }
    }

    #[test]
    fn a_type_nobody_reads_and_part_of_a_block_are_refused_by_name() {
        for bad in [info(7, &[32, 2]), info(TYPE_Q5_0, &[33, 1])] {
            let err = format!("{:#}", held_bytes(&bad).unwrap_err());
            assert!(err.contains("blk.0.ffn_down.weight"), "{err}");
        }
    }
}
