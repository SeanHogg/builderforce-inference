//! How a decode region may compute a weight type's rows: the candidates each kernel table
//! lists per type (registry data, [`super::Kernels::decode_steps`]). Every candidate gives
//! the same bits; which one is fastest depends on the CPU's memory system, so
//! `cpu::decode_pick` times them on the real regions.

use super::decode_rows::{AheadFn, RowsFn};
use super::Kernels;
use bfi_gguf::{TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};

/// One way to run a type's decode rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodeStep {
    /// The 1-row tile, row after row.
    Tile,
    /// [`DecodeStep::Tile`], hinting the rows ahead (`super::ahead`).
    TileAhead,
    /// The type's 8-row pass (`super::decode_rows`).
    Rows,
    /// [`DecodeStep::Rows`], hinting the passes ahead.
    RowsAhead,
}

impl DecodeStep {
    pub(crate) const ALL: [DecodeStep; 4] =
        [DecodeStep::Tile, DecodeStep::TileAhead, DecodeStep::Rows, DecodeStep::RowsAhead];

    /// The name `BFI_DECODE_STEP` takes and the bench prints.
    pub(crate) fn name(self) -> &'static str {
        match self {
            DecodeStep::Tile => "tile",
            DecodeStep::TileAhead => "tile+prefetch",
            DecodeStep::Rows => "rows",
            DecodeStep::RowsAhead => "rows+prefetch",
        }
    }
}

/// A [`DecodeStep`] of one type with its kernel looked up.
#[derive(Clone, Copy)]
pub(crate) enum StepKernel {
    Tile { ahead: bool },
    /// `sums`: the pass reads the activation sums (`decode_rows::Format::sums`).
    Rows { rows: RowsFn, sums: bool },
    RowsAhead { rows: AheadFn, sums: bool },
}

/// The ways a decode may run each type in every native table, the default first: what
/// `cpu::decode_pick` times. (The lists are equal on x86_64 and aarch64; the kernels
/// behind them are each table's.)
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) const DECODE_STEPS: &[(u32, &[DecodeStep])] = &[
    (TYPE_Q1_0, PASSES),
    (TYPE_Q8_0, PASSES),
    (TYPE_Q4_K, TILES),
    (TYPE_Q5_K, TILES),
    (TYPE_Q6_K, TILES),
];
const TILES: &[DecodeStep] = &[DecodeStep::Tile, DecodeStep::TileAhead];
const PASSES: &[DecodeStep] = &[DecodeStep::Rows, DecodeStep::RowsAhead];

impl Kernels {
    /// `type_id`'s candidates, the default first (a type the table does not list has only
    /// its tile).
    pub(crate) fn steps(&self, type_id: u32) -> &'static [DecodeStep] {
        self.decode_steps.iter().find(|(id, _)| *id == type_id).map_or(&[DecodeStep::Tile], |&(_, s)| s)
    }

    /// `step` of `type_id` with its kernel; the tile when the table has no pass for it.
    pub(crate) fn step_kernel(&self, type_id: u32, step: DecodeStep) -> StepKernel {
        let entry = self.decode_rows.iter().find(|d| d.format.type_id == type_id);
        match (step, entry) {
            (DecodeStep::Rows, Some(d)) => StepKernel::Rows { rows: d.rows, sums: d.format.sums },
            (DecodeStep::RowsAhead, Some(d)) => StepKernel::RowsAhead { rows: d.rows_ahead, sums: d.format.sums },
            (DecodeStep::TileAhead, _) => StepKernel::Tile { ahead: true },
            _ => StepKernel::Tile { ahead: false },
        }
    }
}

/// `type_id`'s candidates in the active table.
pub(crate) fn steps(type_id: u32) -> &'static [DecodeStep] {
    super::kernels().steps(type_id)
}

/// [`Kernels::step_kernel`] of the active table.
pub(crate) fn step_kernel(type_id: u32, step: DecodeStep) -> StepKernel {
    super::kernels().step_kernel(type_id, step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_listed_step_has_its_kernel_and_every_pass_is_listed() {
        for k in crate::simd::detected_tables() {
            for &(id, steps) in k.decode_steps {
                assert!(!steps.is_empty(), "type {id}");
                for (i, s) in steps.iter().enumerate() {
                    assert!(!steps[..i].contains(s), "type {id}: {s:?} twice");
                    let pass = matches!(s, DecodeStep::Rows | DecodeStep::RowsAhead);
                    let kernel = !matches!(k.step_kernel(id, *s), StepKernel::Tile { .. });
                    assert_eq!(pass, kernel, "type {id}: {s:?}");
                }
            }
            for d in k.decode_rows {
                let id = d.format.type_id;
                assert!(k.steps(id).contains(&DecodeStep::Rows) || k.steps(id).contains(&DecodeStep::RowsAhead), "type {id}");
            }
        }
    }

    #[test]
    fn a_type_the_table_does_not_list_has_only_its_tile() {
        assert_eq!(crate::simd::scalar_kernels().steps(bfi_gguf::TYPE_Q8_0), [DecodeStep::Tile]);
    }
}
