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
    /// The table's second one-row kernel of the type, row after row
    /// ([`super::Kernels::decode_streams`]).
    Stream,
    /// [`DecodeStep::Stream`], hinting ahead.
    StreamAhead,
    /// A weight stored as interleaved groups, on its layout's kernel (`super::layout`).
    Groups,
    /// [`DecodeStep::Groups`], hinting ahead (`super::ahead::StreamHint`).
    GroupsAhead,
}

/// The candidates of a weight stored as interleaved groups, of any type.
pub(crate) const GROUP_STEPS: &[DecodeStep] = &[DecodeStep::Groups, DecodeStep::GroupsAhead];

impl DecodeStep {
    pub(crate) const ALL: [DecodeStep; 8] = [
        DecodeStep::Tile,
        DecodeStep::TileAhead,
        DecodeStep::Rows,
        DecodeStep::RowsAhead,
        DecodeStep::Stream,
        DecodeStep::StreamAhead,
        DecodeStep::Groups,
        DecodeStep::GroupsAhead,
    ];

    /// The name `BFI_DECODE_STEP` takes and the bench prints.
    pub(crate) fn name(self) -> &'static str {
        match self {
            DecodeStep::Tile => "tile",
            DecodeStep::TileAhead => "tile+prefetch",
            DecodeStep::Rows => "rows",
            DecodeStep::RowsAhead => "rows+prefetch",
            DecodeStep::Stream => "stream",
            DecodeStep::StreamAhead => "stream+prefetch",
            DecodeStep::Groups => "groups",
            DecodeStep::GroupsAhead => "groups+prefetch",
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

#[cfg(test)]
impl StepKernel {
    /// Whether this is a multi-row kernel, and whether it hints ahead.
    pub(crate) fn kind(&self) -> (bool, bool) {
        match *self {
            StepKernel::Tile { ahead } => (false, ahead),
            StepKernel::Rows { .. } => (true, false),
            StepKernel::RowsAhead { .. } => (true, true),
        }
    }
}

/// Every type's candidates, given `Q8_0`'s and the K-quants'.
macro_rules! decode_steps {
    ($q8_0:expr, $k:expr) => {
        &[(TYPE_Q1_0, PASSES), (TYPE_Q8_0, $q8_0), (TYPE_Q4_K, $k), (TYPE_Q5_K, $k), (TYPE_Q6_K, $k)]
    };
}

/// The ways a decode may run each type in every native table, the default first: what
/// `cpu::decode_pick` times. (The lists are equal on x86_64 and aarch64; the kernels
/// behind them are each table's.)
///
/// The default is what runs until the shape is timed and whenever no candidate leads it, so
/// it must be no slower on any CPU than the step an earlier release ran there: a faster kernel that
/// loses on some CPU is listed after the step it would replace, not in its place.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) const DECODE_STEPS: &[(u32, &[DecodeStep])] = decode_steps!(PASSES, TILES);
/// [`DECODE_STEPS`] of the AVX-512 VNNI table. The `Q8_0` stream beats the pass on one server
/// CPU and loses to it on another that runs the same table (run 51746051569). The K-quant
/// stream without hints is 15 to 33% slower than the tile on a Xeon 6975P-C (Qwen3-0.6B, 1.7B
/// and 4B), and with them about 50% faster (0.6B; run 51766605609);
/// `docs/bench/decode-steps-2026-12-25.md`. The tile with hints stays listed for the CPUs no run
/// covered (Ice Lake, Zen 5): an earlier release could pick it there.
#[cfg(target_arch = "x86_64")]
pub(crate) const DECODE_STEPS_STREAM: &[(u32, &[DecodeStep])] =
    decode_steps!(&[DecodeStep::Rows, DecodeStep::RowsAhead, DecodeStep::StreamAhead], K_STREAMS);
#[cfg(target_arch = "x86_64")]
const K_STREAMS: &[DecodeStep] =
    &[DecodeStep::Tile, DecodeStep::TileAhead, DecodeStep::Stream, DecodeStep::StreamAhead];
const TILES: &[DecodeStep] = &[DecodeStep::Tile, DecodeStep::TileAhead];
const PASSES: &[DecodeStep] = &[DecodeStep::Rows, DecodeStep::RowsAhead];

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
            (DecodeStep::Stream | DecodeStep::StreamAhead, _) => self
                .decode_streams
                .iter()
                .find(|(id, s, _)| (*id, *s) == (type_id, step))
                .map_or(StepKernel::Tile { ahead: step == DecodeStep::StreamAhead }, |&(_, _, k)| k),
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
            for (id, step, _) in k.decode_streams {
                assert!(k.steps(*id).contains(step), "type {id}: a {step:?} kernel no step runs");
            }
            for d in k.decode_rows {
                let id = d.format.type_id;
                assert!(k.steps(id).contains(&DecodeStep::Rows) || k.steps(id).contains(&DecodeStep::RowsAhead), "type {id}");
            }
        }
    }

    #[test]
    fn regression_every_table_starts_the_k_quants_on_the_tile_and_the_others_on_the_pass() {
        // The AVX-512 VNNI table's default was its zmm row, slower on a Xeon than the tile.
        for k in crate::simd::detected_tables().into_iter().filter(|k| !k.decode_steps.is_empty()) {
            for id in [TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K] {
                assert_eq!(k.steps(id)[0], DecodeStep::Tile, "type {id}");
            }
            for id in [TYPE_Q1_0, TYPE_Q8_0] {
                assert_eq!(k.steps(id)[0], DecodeStep::Rows, "type {id}");
            }
        }
    }

    #[test]
    fn regression_every_table_can_still_pick_the_k_quant_steps_an_earlier_release_had() {
        for k in crate::simd::detected_tables().into_iter().filter(|k| !k.decode_steps.is_empty()) {
            for id in [TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K] {
                assert!(TILES.iter().all(|s| k.steps(id).contains(s)), "type {id}: {:?}", k.steps(id));
            }
        }
    }

    #[test]
    fn a_type_the_table_does_not_list_has_only_its_tile() {
        assert_eq!(crate::simd::scalar_kernels().steps(bfi_gguf::TYPE_Q8_0), [DecodeStep::Tile]);
    }
}
