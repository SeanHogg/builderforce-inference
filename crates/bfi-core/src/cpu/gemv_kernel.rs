//! One weight of a decode GEMV ([`super::gemv`]): its row kernel, resolved once per call,
//! and the activation formats the kernels read.

use super::decode_pick::{self, Part};
use super::ggml_ty;
use super::matmul::RowKernel;
use super::weight_rows::interleaved_dots;
use crate::interleaved::Interleaved;
use crate::simd;
use crate::simd::act::{BlockQ8K, BlockQ8_0};
use crate::simd::decode_rows::DecodeActs;
use crate::simd::decode_step::{self, DecodeStep, StepKernel, GROUP_STEPS};
use crate::simd::layout::LayoutDot;
use crate::simd::{QuantDot, QuantTile};
use crate::tensor::{Storage, Tensor};

/// One weight's row dot, resolved once per call.
#[derive(Clone, Copy)]
pub(super) enum Kernel<'a> {
    /// A type with an integer tile over quantized activations (`Q8_K` or `Q8_0`, the
    /// [`QuantTile`]'s kind). [`Kernel::dots`] runs the region's decode step
    /// (`simd::decode_step`: the tile, or an 8-row pass, with or without prefetch); a
    /// single row ([`Kernel::dot`]) runs the type's tile. All give the same bits.
    Tile(&'static QuantDot, StepKernel, &'a [u8], usize),
    /// A weight stored as interleaved groups, on one of its layout's two kernels (with or
    /// without prefetch), 16 rows at a time. The tile's bits.
    Group(&'a Interleaved, LayoutDot),
    Row(RowKernel, &'a [u8], usize),
    F32(&'a [f32], usize),
}

/// `out[i]` = row `r0 + i` of `w` · the activations its layout reads.
#[inline]
fn group_dots(w: &Interleaved, dot: LayoutDot, r0: usize, a: &Acts<'_>, out: &mut [f32]) {
    match dot {
        LayoutDot::Q8K(dot) => interleaved_dots(w, dot, r0, a.q8k, out),
        LayoutDot::Q8_0(dot) => interleaved_dots(w, dot, r0, a.q8_0, out),
    }
}

#[cfg(test)]
thread_local! {
    /// Whether the last tile step [`Kernel::dots`] ran on this thread hinted ahead.
    pub(super) static RAN_AHEAD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The activation row in every format a call's kernels read.
pub(super) struct Acts<'a> {
    pub x: &'a [f32],
    pub q8k: &'a [BlockQ8K],
    pub q8_0: &'a [BlockQ8_0],
    /// `Σ qs` of each `q8_0` block (`decode_rows::act_sums`), for a decode-rows entry
    /// whose format reads them (`Format::sums`); empty when no kernel of the call does.
    pub q8_0_sums: &'a [i32],
}

impl<'a> Kernel<'a> {
    /// Whether the quantized activations [`Kernel::dot`] reads are `Q8_K` (else `Q8_0`);
    /// `None` for a kernel over the f32 ones.
    fn quantized_as_q8k(&self) -> Option<bool> {
        match self {
            Kernel::Tile(q, ..) => Some(matches!(q.tile, QuantTile::Q8K(..))),
            Kernel::Group(_, dot) => Some(matches!(dot, LayoutDot::Q8K(_))),
            Kernel::Row(..) | Kernel::F32(..) => None,
        }
    }

    /// Whether [`Kernel::dot`] reads the `Q8_0` activations.
    pub(super) fn reads_q8_0(&self) -> bool {
        self.quantized_as_q8k() == Some(false)
    }

    /// Whether [`Kernel::dot`] reads the `Q8_K` activations.
    pub(super) fn reads_q8k(&self) -> bool {
        self.quantized_as_q8k() == Some(true)
    }

    /// Whether [`Kernel::dots`] runs a decode-rows pass that reads the `Q8_0` sums.
    pub(super) fn reads_q8_0_sums(&self) -> bool {
        matches!(self, Kernel::Tile(_, StepKernel::Rows { sums: true, .. } | StepKernel::RowsAhead { sums: true, .. }, ..))
    }

    /// `(type, packed rows, row bytes)` when [`Kernel::dot`] dequantizes the whole row
    /// and dots it with `x` ([`RowKernel::whole_row_dequant`]).
    pub(super) fn whole_row_dequant(&self) -> Option<(&'static bfi_gguf::GgmlType, &'a [u8], usize)> {
        match *self {
            Kernel::Row(k, w, rb) => k.whole_row_dequant().map(|ty| (ty, w, rb)),
            _ => None,
        }
    }

    /// Row `o` · the activations.
    #[inline]
    pub(super) fn dot(&self, o: usize, a: &Acts<'_>) -> f32 {
        let mut y = 0.0f32;
        match *self {
            Kernel::Tile(q, _, w, rb) => {
                let (row, y) = (&w[o * rb..(o + 1) * rb], std::slice::from_mut(&mut y));
                match q.tile {
                    QuantTile::Q8K(tile, _) => tile(row, a.q8k, a.q8k.len(), y),
                    QuantTile::Q8_0(tile, _) => tile(row, a.q8_0, a.q8_0.len(), y),
                }
            }
            Kernel::Group(w, dot) => group_dots(w, dot, o, a, std::slice::from_mut(&mut y)),
            Kernel::Row(k, w, rb) => y = k.dot(&w[o * rb..(o + 1) * rb], a.x),
            Kernel::F32(w, n_in) => y = simd::dot_f32(&w[o * n_in..(o + 1) * n_in], a.x),
        }
        y
    }

    /// `out[i]` = row `r0 + i` · the activations, on the kernel's decode step (one 8-row
    /// pass call, or [`Kernel::dot`] per row; the same bits). `end` is the task's last row
    /// `+ 1`: prefetch hints stop there.
    #[inline]
    pub(super) fn dots(&self, r0: usize, end: usize, a: &Acts<'_>, out: &mut [f32]) {
        let acts = DecodeActs { q8_0: a.q8_0, q8_0_sums: a.q8_0_sums };
        #[cfg(test)]
        if let Kernel::Tile(_, StepKernel::Tile { ahead }, ..) = *self {
            RAN_AHEAD.set(Some(ahead));
        }
        match *self {
            Kernel::Tile(_, StepKernel::Rows { rows, .. }, w, rb) => rows(&w[r0 * rb..(r0 + out.len()) * rb], &acts, out),
            Kernel::Tile(_, StepKernel::RowsAhead { rows, .. }, w, rb) => {
                rows(&w[r0 * rb..(r0 + out.len()) * rb], &acts, w[..end * rb].as_ptr_range().end, out)
            }
            Kernel::Tile(_, StepKernel::Tile { ahead: true }, w, rb) => {
                let end = w[..end * rb].as_ptr_range().end;
                for (i, v) in out.iter_mut().enumerate() {
                    simd::ahead::fetch_row(w[(r0 + i) * rb..].as_ptr(), rb, end);
                    *v = self.dot(r0 + i, a);
                }
            }
            Kernel::Group(w, dot) => group_dots(w, dot, r0, a, out),
            _ => {
                for (i, v) in out.iter_mut().enumerate() {
                    *v = self.dot(r0 + i, a);
                }
            }
        }
    }

    /// The decode steps the weight lists (none for a type without a tile).
    fn steps(&self) -> &'static [DecodeStep] {
        match self {
            Kernel::Tile(q, ..) => decode_step::steps(q.type_id),
            Kernel::Group(..) => GROUP_STEPS,
            _ => &[],
        }
    }

    /// How many candidates a region with this weight has at least.
    pub(super) fn n_steps(&self) -> usize {
        self.steps().len().max(1)
    }

    /// This kernel on candidate `c` of its decode steps.
    pub(super) fn on_candidate(self, c: usize) -> Self {
        match self {
            Kernel::Tile(q, _, w, rb) => {
                let step = decode_pick::step_of(decode_step::steps(q.type_id), c);
                Kernel::Tile(q, decode_step::step_kernel(q.type_id, step), w, rb)
            }
            Kernel::Group(w, _) => {
                let ahead = decode_pick::step_of(GROUP_STEPS, c) == DecodeStep::GroupsAhead;
                Kernel::Group(w, if ahead { w.kernel().dot_ahead } else { w.kernel().dot })
            }
            k => k,
        }
    }

    /// The weight as a region key holds it (in job 0): its GGML type where it runs integer
    /// kernels, else type id 0 (F32) and its bytes per row.
    pub(super) fn part(&self) -> Part {
        let (type_id, bytes, row_bytes) = match *self {
            Kernel::Tile(q, _, w, rb) => (q.type_id, w.len(), rb),
            Kernel::Group(w, _) => (w.kernel().layout.type_id, w.n_rows() * w.row_bytes(), w.row_bytes()),
            Kernel::Row(_, w, rb) => (0, w.len(), rb),
            Kernel::F32(w, n_in) => (0, 4 * w.len(), 4 * n_in),
        };
        Part { job: 0, type_id, row_bytes, rows: bytes / row_bytes.max(1), steps: self.steps() }
    }

    /// The kernel `matmul_q` would run for one token of `w`, or `None` when that path
    /// dequantizes the whole matrix (a row length that is not whole blocks).
    pub(super) fn of(w: &Tensor, n_in: usize) -> anyhow::Result<Option<Kernel<'_>>> {
        let (ggml_id, bytes) = match &w.storage {
            Storage::F32(v) => return Ok(Some(Kernel::F32(v, n_in))),
            Storage::Interleaved(w) => return Ok(Some(Kernel::Group(w, w.kernel().dot))),
            Storage::Quant { ggml_id, bytes, .. } => (*ggml_id, bytes.as_slice()),
        };
        Kernel::packed(ggml_id, bytes, n_in)
    }

    /// The row kernel over packed rows of `n_in` values of GGML type `ggml_id`, or
    /// `None` when a row is not whole blocks.
    pub(super) fn packed(ggml_id: u32, bytes: &[u8], n_in: usize) -> anyhow::Result<Option<Kernel<'_>>> {
        let ty = ggml_ty(ggml_id)?;
        if !n_in.is_multiple_of(ty.block_elems) {
            return Ok(None);
        }
        let rb = n_in / ty.block_elems * ty.block_bytes;
        Ok(Some(match simd::quant_dot(ty.id) {
            Some(q) => Kernel::Tile(q, decode_step::step_kernel(ty.id, decode_step::steps(ty.id)[0]), bytes, rb),
            None => Kernel::Row(RowKernel::new(ty), bytes, rb),
        }))
    }
}
