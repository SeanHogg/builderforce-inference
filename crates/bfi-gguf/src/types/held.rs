//! The type a tensor has in memory. It is the file's, but for a type no kernel reads whose
//! blocks can be rewritten as another's without changing a value: [`HeldAs`] in its table row.

use crate::error::{GgufError, Result};

use super::{lookup_type, GgmlType};

/// What a type is held as.
#[derive(Clone, Copy)]
pub struct HeldAs {
    /// A type of the table with as many weights a block.
    pub id: u32,
    /// Rewrite one block.
    pub convert: fn(&[u8], &mut [u8]),
}

impl GgmlType {
    /// The type this one is held in memory as: itself, but for one with [`HeldAs`].
    pub fn held(&'static self) -> &'static GgmlType {
        self.held_as.map_or(self, |held| lookup_type(held.id).expect("a type is held as one of the table"))
    }

    /// Rewrite whole blocks of this type as [`Self::held`]'s into `out`, which has the size they
    /// take. Blocks held as they are get copied.
    pub fn convert_held(&'static self, data: &[u8], out: &mut [u8]) -> Result<()> {
        let held = self.held();
        if out.len() != self.whole_blocks(data)? * held.block_bytes {
            return Err(GgufError::Truncated);
        }
        let Some(held_as) = self.held_as else {
            out.copy_from_slice(data);
            return Ok(());
        };
        for (src, dst) in data.chunks_exact(self.block_bytes).zip(out.chunks_exact_mut(held.block_bytes)) {
            (held_as.convert)(src, dst);
        }
        Ok(())
    }

    /// How many blocks `data` is, refusing a part of one.
    pub fn whole_blocks(&self, data: &[u8]) -> Result<usize> {
        if !data.len().is_multiple_of(self.block_bytes) {
            return Err(GgufError::UnevenBlocks {
                tensor: self.name.to_string(),
                ty: self.name.to_string(),
                block_bytes: self.block_bytes,
                len: data.len(),
            });
        }
        Ok(data.len() / self.block_bytes)
    }
}

#[cfg(test)]
mod tests {
    use crate::types::{dequant_tensor, synthetic_blocks, TYPES, TYPE_F16, TYPE_Q5_0, TYPE_Q8_0};

    use super::*;

    #[test]
    fn a_type_is_held_as_itself_or_as_one_of_as_many_weights_a_block_that_is() {
        let converted: Vec<_> = TYPES.iter().filter(|ty| ty.held().id != ty.id).map(|ty| (ty.id, ty.held().id)).collect();
        assert_eq!(converted, [(TYPE_Q5_0, TYPE_Q8_0)]);
        for ty in TYPES {
            let held = ty.held();
            assert_eq!((held.block_elems, held.held().id), (ty.block_elems, held.id), "{}", ty.name);
        }
    }

    #[test]
    fn converted_blocks_have_the_same_weights() {
        for ty in TYPES.iter().filter(|ty| ty.block_elems > 1) {
            let data = synthetic_blocks(ty.id, 5, 3).unwrap();
            let mut out = vec![0u8; 5 * ty.held().block_bytes];
            ty.convert_held(&data, &mut out).unwrap();
            let weights = |ty: &GgmlType, bytes: &[u8]| {
                let mut w = vec![0.0f32; 5 * ty.block_elems];
                dequant_tensor(ty, bytes, &mut w).unwrap();
                w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            assert_eq!(weights(ty.held(), &out), weights(ty, &data), "{}", ty.name);
        }
    }

    #[test]
    fn part_of_a_block_or_an_output_of_another_size_is_refused() {
        for id in [TYPE_Q5_0, TYPE_F16] {
            let ty = lookup_type(id).unwrap();
            let (block, held) = (ty.block_bytes, ty.held().block_bytes);
            assert!(matches!(ty.convert_held(&vec![0; 2 * block - 1], &mut vec![0; 2 * held]), Err(GgufError::UnevenBlocks { .. })));
            assert!(matches!(ty.convert_held(&vec![0; 2 * block], &mut vec![0; held]), Err(GgufError::Truncated)));
        }
    }
}
