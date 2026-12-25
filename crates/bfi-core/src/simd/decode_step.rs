//! How a decode region may compute a weight type's rows: the candidates each kernel table
//! lists per type (registry data, [`super::Kernels::decode_steps`]). Every candidate gives
//! the same bits; which one is fastest depends on the CPU's memory system, so
//! `cpu::decode_pick` times them on the real regions.

use super::decode_rows::{AheadFn, RowsFn};
use super::Kernels;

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
    /// The type's kernel that reduces several blocks of ONE row together
    /// ([`super::Kernels::decode_streams`]): one sequential read, hinted ahead.
    StreamAhead,
}

impl DecodeStep {
    pub(crate) const ALL: [DecodeStep; 5] =
        [DecodeStep::Tile, DecodeStep::TileAhead, DecodeStep::Rows, DecodeStep::RowsAhead, DecodeStep::StreamAhead];

    /// The name `BFI_DECODE_STEP` takes and the bench prints.
    pub(crate) fn name(self) -> &'static str {
        match self {
            DecodeStep::Tile => "tile",
            DecodeStep::TileAhead => "tile+prefetch",
            DecodeStep::Rows => "rows",
            DecodeStep::RowsAhead => "rows+prefetch",
            DecodeStep::StreamAhead => "stream+prefetch",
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

impl Kernels {
    /// `type_id`'s candidates, the default first (a type the table does not list has only
    /// its tile).
    pub(crate) fn steps(&self, type_id: u32) -> &'static [DecodeStep] {
        self.decode_steps.iter().find(|(id, _)| *id == type_id).map_or(&[DecodeStep::Tile], |&(_, s)| s)
    }

    /// `step` of `type_id` with its kernel; the tile when the table has none for it.
    pub(crate) fn step_kernel(&self, type_id: u32, step: DecodeStep) -> StepKernel {
        let entry = self.decode_rows.iter().find(|d| d.format.type_id == type_id);
        match (step, entry) {
            (DecodeStep::Rows, Some(d)) => StepKernel::Rows { rows: d.rows, sums: d.format.sums },
            (DecodeStep::RowsAhead, Some(d)) => StepKernel::RowsAhead { rows: d.rows_ahead, sums: d.format.sums },
            (DecodeStep::StreamAhead, _) => self
                .decode_streams
                .iter()
                .find(|(id, _)| *id == type_id)
                .map_or(StepKernel::Tile { ahead: true }, |&(_, k)| k),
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
                    let pass = !matches!(s, DecodeStep::Tile | DecodeStep::TileAhead);
                    let kernel = !matches!(k.step_kernel(id, *s), StepKernel::Tile { .. });
                    assert_eq!(pass, kernel, "type {id}: {s:?}");
                }
            }
            for (id, _) in k.decode_streams {
                assert!(k.steps(*id).contains(&DecodeStep::StreamAhead), "type {id}: a stream kernel no step runs");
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
