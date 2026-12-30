//! GGML type registry. Layouts are data, not a pile of `match` arms.
//!
//! Adding a type = one table row below + one file in this directory.
//! PQ2_0 (id 142) and PTQ1_0 (id 143) match the PrismML llama.cpp fork
//! (`ggml-common.h` / `ggml-quants.c`), as does Q1_0 (id 41, 1-bit Bonsai).
//! Ported files keep the MIT notice.

mod bf16;
mod codes;
mod dot;
mod f16;
mod f32;
mod held;
mod k_scale;
mod pq2_0;
mod ptq1_0;
mod q1_0;
mod q4_0;
mod q4_k;
mod q5_0;
mod q5_k;
mod q6_k;
mod q8_0;
mod synthetic;
#[cfg(test)]
mod test_blocks;

pub use bf16::dequant_bf16;
pub use codes::{
    pq2_0_codes, ptq1_0_codes, q1_0_codes, q8_0_codes, unpack_q4_k, unpack_q5_k, unpack_q6_k, CodesFn,
    KBlock, KUnpackFn,
};
pub use f16::dequant_f16;
pub use f32::dequant_f32;
pub use held::HeldAs;
pub use k_scale::{get_scale_min_k4, unpack_scale_min_k4};
pub use pq2_0::{dequantize_row_pq2_0, quantize_row_pq2_0, vec_dot_pq2_0, BLOCK_PQ2_0_BYTES, QK_PQ2_0};
pub use ptq1_0::{dequantize_row_ptq1_0, vec_dot_ptq1_0, BLOCK_PTQ1_0_BYTES, QK_PTQ1_0};
pub use q1_0::{dequantize_row_q1_0, BLOCK_Q1_0_BYTES, QK1_0, quantize_row_q1_0, vec_dot_q1_0};
pub use q4_0::{dequant_q4_0, vec_dot_q4_0};
pub use q4_k::{dequant_q4_k, vec_dot_q4_k};
pub use q5_0::{dequant_q5_0, q5_0_codes, vec_dot_q5_0, BLOCK_Q5_0_BYTES};
pub use q5_k::{dequant_q5_k, vec_dot_q5_k};
pub use q6_k::{dequant_q6_k, vec_dot_q6_k};
pub use q8_0::{dequant_q8_0, vec_dot_q8_0};
pub use synthetic::{synthetic_blocks, synthetic_floats};

use crate::error::{GgufError, Result};

pub const TYPE_F32: u32 = 0;
pub const TYPE_F16: u32 = 1;
pub const TYPE_Q4_0: u32 = 2;
pub const TYPE_Q5_0: u32 = 6;
pub const TYPE_Q8_0: u32 = 8;
pub const TYPE_Q4_K: u32 = 12;
pub const TYPE_Q5_K: u32 = 13;
pub const TYPE_Q6_K: u32 = 14;
pub const TYPE_BF16: u32 = 30;
/// PrismML 1-bit: 128 sign bits + f16 scale (18 bytes). Fork `ggml.h` id 41.
pub const TYPE_Q1_0: u32 = 41;
/// PrismML packed 2-bit. Identical layout to llama.cpp `Q2_0` (id 42).
pub const TYPE_PQ2_0: u32 = 142;
/// PrismML packed ternary. Identical layout to llama.cpp `TQ1_0` (id 34) with QK=128.
pub const TYPE_PTQ1_0: u32 = 143;

/// Elements per K-quant super-block (`Q4_K`, `Q5_K`, `Q6_K`; ggml `QK_K`).
pub const QK_K: usize = 256;
/// Elements per `Q8_0` block (ggml `QK8_0`).
pub const QK8_0: usize = 32;
/// `Q8_0` block: f16 scale + 32 × i8.
pub const BLOCK_Q8_0_BYTES: usize = 2 + QK8_0;
/// `Q4_K` block: f16 d, f16 dmin, 12 scale bytes, 128 nibble bytes.
pub const BLOCK_Q4_K_BYTES: usize = 4 + 12 + QK_K / 2;
/// `Q5_K` block: f16 d, f16 dmin, 12 scale bytes, 32 high-bit bytes, 128 nibble bytes.
pub const BLOCK_Q5_K_BYTES: usize = 4 + 12 + QK_K / 8 + QK_K / 2;
/// `Q6_K` block: 128 low-nibble bytes, 64 high-bit bytes, 16 i8 scales, f16 d.
pub const BLOCK_Q6_K_BYTES: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;

/// A block format's fused dot product: packed blocks · f32 activations.
pub type VecDot = fn(&[u8], &[f32]) -> f32;

/// One GGML / GGUF tensor type.
#[derive(Clone, Copy)]
pub struct GgmlType {
    pub id: u32,
    pub name: &'static str,
    pub block_elems: usize,
    pub block_bytes: usize,
    /// One block's weights; any number of them for a type of one weight a block.
    pub dequant_row: fn(&[u8], &mut [f32]),
    pub vec_dot: Option<VecDot>,
    /// What a matrix of this type is in memory, for a type no kernel reads ([`GgmlType::held`]).
    pub held_as: Option<HeldAs>,
}

impl std::fmt::Debug for GgmlType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgmlType")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("block_elems", &self.block_elems)
            .field("block_bytes", &self.block_bytes)
            .finish()
    }
}

impl GgmlType {
    pub fn bytes_for_elems(&self, n: u64) -> Option<u64> {
        let be = self.block_elems as u64;
        if !n.is_multiple_of(be) {
            return None;
        }
        (n / be).checked_mul(self.block_bytes as u64)
    }
}

const fn t(
    id: u32,
    name: &'static str,
    block_elems: usize,
    block_bytes: usize,
    dequant_row: fn(&[u8], &mut [f32]),
    vec_dot: Option<VecDot>,
) -> GgmlType {
    GgmlType {
        id,
        name,
        block_elems,
        block_bytes,
        dequant_row,
        vec_dot,
        held_as: None,
    }
}

/// Types we load (M1/M2 + Q1_0). Anything else is an error that names the id.
pub static TYPES: &[GgmlType] = &[
    t(
        TYPE_F32,
        "F32",
        1,
        4,
        crate::types::f32::dequant_f32,
        None,
    ),
    t(
        TYPE_F16,
        "F16",
        1,
        2,
        crate::types::f16::dequant_f16,
        None,
    ),
    t(
        TYPE_Q4_0,
        "Q4_0",
        32,
        18,
        crate::types::q4_0::dequant_q4_0,
        Some(crate::types::q4_0::vec_dot_q4_0),
    ),
    GgmlType {
        held_as: Some(HeldAs { id: TYPE_Q8_0, convert: crate::types::q5_0::q5_0_to_q8_0 }),
        ..t(
            TYPE_Q5_0,
            "Q5_0",
            32,
            BLOCK_Q5_0_BYTES,
            crate::types::q5_0::dequant_q5_0,
            Some(crate::types::q5_0::vec_dot_q5_0),
        )
    },
    t(
        TYPE_Q8_0,
        "Q8_0",
        QK8_0,
        BLOCK_Q8_0_BYTES,
        crate::types::q8_0::dequant_q8_0,
        Some(crate::types::q8_0::vec_dot_q8_0),
    ),
    t(
        TYPE_Q4_K,
        "Q4_K",
        QK_K,
        BLOCK_Q4_K_BYTES,
        crate::types::q4_k::dequant_q4_k,
        Some(crate::types::q4_k::vec_dot_q4_k),
    ),
    t(
        TYPE_Q5_K,
        "Q5_K",
        QK_K,
        BLOCK_Q5_K_BYTES,
        crate::types::q5_k::dequant_q5_k,
        Some(crate::types::q5_k::vec_dot_q5_k),
    ),
    t(
        TYPE_Q6_K,
        "Q6_K",
        QK_K,
        BLOCK_Q6_K_BYTES,
        crate::types::q6_k::dequant_q6_k,
        Some(crate::types::q6_k::vec_dot_q6_k),
    ),
    t(
        TYPE_BF16,
        "BF16",
        1,
        2,
        crate::types::bf16::dequant_bf16,
        None,
    ),
    t(
        TYPE_PQ2_0,
        "PQ2_0",
        QK_PQ2_0,
        BLOCK_PQ2_0_BYTES,
        crate::types::pq2_0::dequantize_row_pq2_0,
        Some(crate::types::pq2_0::vec_dot_pq2_0),
    ),
    t(
        TYPE_PTQ1_0,
        "PTQ1_0",
        QK_PTQ1_0,
        BLOCK_PTQ1_0_BYTES,
        crate::types::ptq1_0::dequantize_row_ptq1_0,
        Some(crate::types::ptq1_0::vec_dot_ptq1_0),
    ),
    t(
        TYPE_Q1_0,
        "Q1_0",
        crate::types::q1_0::QK1_0,
        crate::types::q1_0::BLOCK_Q1_0_BYTES,
        crate::types::q1_0::dequantize_row_q1_0,
        Some(crate::types::q1_0::vec_dot_q1_0),
    ),
];

pub fn lookup_type(id: u32) -> Option<&'static GgmlType> {
    TYPES.iter().find(|t| t.id == id)
}

pub fn type_by_name(name: &str) -> Option<&'static GgmlType> {
    TYPES.iter().find(|t| t.name.eq_ignore_ascii_case(name))
}

pub fn require_type(id: u32, tensor: &str) -> Result<&'static GgmlType> {
    lookup_type(id).ok_or_else(|| GgufError::UnknownGgmlType {
        id,
        tensor: tensor.to_string(),
    })
}

/// Dequantize a whole tensor (or a contiguous row-group) into `out`.
pub fn dequant_tensor(ty: &GgmlType, data: &[u8], out: &mut [f32]) -> Result<()> {
    let need = ty.whole_blocks(data)? * ty.block_elems;
    if out.len() < need {
        return Err(GgufError::Truncated);
    }
    if ty.block_elems == 1 {
        (ty.dequant_row)(data, &mut out[..need]);
        return Ok(());
    }
    for (src, dst) in data.chunks_exact(ty.block_bytes).zip(out.chunks_exact_mut(ty.block_elems)) {
        (ty.dequant_row)(src, dst);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
