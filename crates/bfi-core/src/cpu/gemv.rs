//! Decode (one token) GEMV for several weights at once, in ONE parallel region.
//!
//! A decode step multiplies the same activation row by several matrices (Q/K/V, gate
//! and up) and follows each product with an elementwise op (residual add, SiLU·mul).
//! Run one matmul per call and each product is its own fork-join, the activation row is
//! re-quantized for every matrix, and the elementwise op is another pass (often another
//! fork-join). Here a call takes [`Job`]s — each one or two weights with an
//! [`Epilogue`] — quantizes the activation row once per format the weights consume,
//! splits every job's output rows into tasks, and runs all tasks in a single region;
//! a task computes its rows' dots and applies the epilogue in place.
//!
//! Each row's dot is the same kernel call the 1-token matmul makes (`super::qmatmul`:
//! the type's tile at width 1, or its row kernel; a type with a multi-row decode
//! kernel, `simd::decode_rows`, runs that over a task's rows at once and gets the
//! tile's bits), and the epilogues are the same float ops as `add` / `swiglu`, so
//! results equal `matmul_q` + `add` / `swiglu` bit for bit — and so a decode still
//! equals the same token's prefill row.

use std::cell::Cell;

use anyhow::{bail, ensure};

use super::matmul::RowKernel;
use super::{ggml_ty, silu_f};
use crate::simd::act::{quantize_rows_into, ActBlock, BlockQ8K, BlockQ8_0};
use crate::simd::decode_rows::{self as rows_decode, DecodeActs, DecodeRows};
use crate::simd::QuantTile;
use crate::tensor::{matmul_dims, Storage, Tensor};
use crate::{par, scratch, simd};

/// What a job writes for output row `o` from its weights' dots `y[0]` (and `y[1]`).
#[derive(Clone, Copy)]
pub(crate) enum Epilogue<'a> {
    /// `out[o] = y0`
    Store,
    /// `out[o] = residual[o] + y0` (`Backend::add`'s operand order).
    Add(&'a [f32]),
    /// `out[o] = silu(y0) · y1` (`Backend::swiglu(gate, up)`).
    SwiGlu,
}

/// One output of a fused call: `out = epilogue(x · W₀ᵀ [, x · W₁ᵀ])`.
pub(crate) struct Job<'a> {
    pub weights: &'a [&'a Tensor],
    pub epilogue: Epilogue<'a>,
    pub out: &'a mut [f32],
}

/// One weight's row dot, resolved once per call.
#[derive(Clone, Copy)]
pub(super) enum Kernel<'a> {
    /// A type with an integer tile over quantized activations (`Q8_K` or `Q8_0`, the
    /// [`QuantTile`]'s kind). With a multi-row decode kernel (`simd::decode_rows`, any
    /// activation kind) [`Kernel::dots`] runs that over many rows per call; a single row
    /// ([`Kernel::dot`]) keeps the type's tile. Both give the same bits.
    Tile(QuantTile, Option<&'static DecodeRows>, &'a [u8], usize),
    Row(RowKernel, &'a [u8], usize),
    F32(&'a [f32], usize),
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
    /// Whether [`Kernel::dot`] reads the `Q8_0` activations.
    pub(super) fn reads_q8_0(&self) -> bool {
        matches!(self, Kernel::Tile(QuantTile::Q8_0(..), ..))
    }

    /// Whether [`Kernel::dot`] reads the `Q8_K` activations.
    fn reads_q8k(&self) -> bool {
        matches!(self, Kernel::Tile(QuantTile::Q8K(..), ..))
    }

    /// Whether [`Kernel::dots`] runs a decode-rows entry that reads the `Q8_0` sums.
    fn reads_q8_0_sums(&self) -> bool {
        matches!(self, Kernel::Tile(_, Some(d), ..) if d.format.sums)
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
            Kernel::Tile(tile, _, w, rb) => {
                let (row, y) = (&w[o * rb..(o + 1) * rb], std::slice::from_mut(&mut y));
                match tile {
                    QuantTile::Q8K(tile, _) => tile(row, a.q8k, a.q8k.len(), y),
                    QuantTile::Q8_0(tile, _) => tile(row, a.q8_0, a.q8_0.len(), y),
                }
            }
            Kernel::Row(k, w, rb) => y = k.dot(&w[o * rb..(o + 1) * rb], a.x),
            Kernel::F32(w, n_in) => y = simd::dot_f32(&w[o * n_in..(o + 1) * n_in], a.x),
        }
        y
    }

    /// `out[i]` = row `r0 + i` · the activations: one multi-row call for a
    /// [`Kernel::Tile`] with a decode-rows entry, else [`Kernel::dot`] per row (the same
    /// bits either way).
    #[inline]
    pub(super) fn dots(&self, r0: usize, a: &Acts<'_>, out: &mut [f32]) {
        match *self {
            Kernel::Tile(_, Some(entry), w, rb) => {
                let acts = DecodeActs { q8_0: a.q8_0, q8_0_sums: a.q8_0_sums, q8k: a.q8k };
                (entry.rows)(&w[r0 * rb..(r0 + out.len()) * rb], &acts, out)
            }
            Kernel::Tile(_, None, w, rb) if simd::ahead::variant().1 => {
                let end = w[..(r0 + out.len()) * rb].as_ptr_range().end;
                for (i, v) in out.iter_mut().enumerate() {
                    simd::ahead::fetch_run(w[(r0 + i) * rb..].as_ptr(), rb, end);
                    *v = self.dot(r0 + i, a);
                }
            }
            _ => {
                for (i, v) in out.iter_mut().enumerate() {
                    *v = self.dot(r0 + i, a);
                }
            }
        }
    }

    /// The kernel `matmul_q` would run for one token of `w`, or `None` when that path
    /// dequantizes the whole matrix (a row length that is not whole blocks).
    fn of(w: &Tensor, n_in: usize) -> anyhow::Result<Option<Kernel<'_>>> {
        let (ggml_id, bytes) = match &w.storage {
            Storage::F32(v) => return Ok(Some(Kernel::F32(v, n_in))),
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
            Some(q) => Kernel::Tile(q.tile, simd::decode_rows(ty.id).filter(|_| !simd::ahead::variant().0), bytes, rb),
            None => Kernel::Row(RowKernel::new(ty), bytes, rb),
        }))
    }
}

/// Fewest rows in a task (a task's fixed cost against its work).
const MIN_TASK_ROWS: usize = 16;

/// Rows of the up projection a SwiGLU task holds on its stack at a time (the gate's go
/// straight into the output).
const SWIGLU_CHUNK: usize = 64;

/// Run `jobs` for the single activation row `x` (`n_in` floats). `Ok(false)` (nothing
/// written) when a weight has no row kernel on this path; the caller then composes the
/// unfused ops.
pub(crate) fn run(x: &[f32], n_in: usize, jobs: Vec<Job<'_>>) -> anyhow::Result<bool> {
    let mut kernels = Vec::with_capacity(jobs.len());
    for job in &jobs {
        let mut ks = [None; 2];
        if job.weights.is_empty() || job.weights.len() > 2 {
            bail!("gemv: a job takes one or two weights, got {}", job.weights.len());
        }
        for (k, w) in ks.iter_mut().zip(job.weights) {
            match Kernel::of(w, n_in)? {
                Some(kernel) => *k = Some(kernel),
                None => return Ok(false),
            }
        }
        kernels.push(ks);
    }
    let needs = |f: fn(&Kernel<'_>) -> bool| kernels.iter().flatten().flatten().any(f);
    let n_q8k = if needs(|k| k.reads_q8k()) { n_in / BlockQ8K::ELEMS } else { 0 };
    let n_q8_0 = if needs(|k| k.reads_q8_0()) { n_in / BlockQ8_0::ELEMS } else { 0 };
    // Only a format whose decode pass reads `Σy` (`Format::sums`) has them computed.
    let n_sums = if needs(|k| k.reads_q8_0_sums()) { n_q8_0 } else { 0 };
    scratch::with(BlockQ8K::scratch(), n_q8k, BlockQ8K::ZERO, |q8k| {
        scratch::with(BlockQ8_0::scratch(), n_q8_0, BlockQ8_0::ZERO, |q8_0| {
            scratch::with(rows_decode::sums_scratch(), n_sums, 0, |q8_0_sums| {
                if n_q8k > 0 {
                    quantize_rows_into(x, 1, n_in, q8k);
                }
                if n_q8_0 > 0 {
                    quantize_rows_into(x, 1, n_in, q8_0);
                }
                // Once per call: every task and SwiGLU chunk shares the sums.
                if n_sums > 0 {
                    rows_decode::act_sums(q8_0, q8_0_sums);
                }
                let acts = Acts { x, q8k, q8_0, q8_0_sums };
                run_tasks(&acts, &kernels, jobs);
            })
        })
    });
    Ok(true)
}

thread_local! {
    /// One region's task descriptors, reused across calls (no per-region allocation).
    static TASKS: Cell<Vec<Task>> = const { Cell::new(Vec::new()) };
}

/// One task of a [`run_tasks`] region: `len` output rows of job `job` from row `r0`,
/// written at `out`, and the job's epilogue. Raw pointers so the descriptor is `'static`
/// (it lives in [`TASKS`]); they point into the call's `jobs`, alive for the region.
#[derive(Clone, Copy)]
struct Task {
    job: usize,
    r0: usize,
    out: *mut f32,
    len: usize,
    tail: Tail,
}

/// [`Epilogue`] with the residual as a raw `(ptr, len)`.
#[derive(Clone, Copy)]
enum Tail {
    Store,
    Add(*const f32, usize),
    SwiGlu,
}

impl Task {
    const EMPTY: Task = Task { job: 0, r0: 0, out: std::ptr::null_mut(), len: 0, tail: Tail::Store };
}

// SAFETY: a region's tasks write disjoint output ranges (`chunks_mut` of distinct jobs'
// outputs), each task index runs exactly once (`par::for_each_index`), and the
// residuals are only read; every pointer outlives the region (`jobs` is dropped after).
unsafe impl Sync for Task {}
unsafe impl Send for Task {}

/// Split every job's rows into tasks and run them all in one parallel region. The tasks
/// (the same split and order as before) are descriptors in a reused per-thread buffer,
/// each run by its index.
fn run_tasks(acts: &Acts<'_>, kernels: &[[Option<Kernel<'_>>; 2]], mut jobs: Vec<Job<'_>>) {
    let total: usize = jobs.iter().map(|j| j.out.len()).sum();
    let rows = par::task_len(total, MIN_TASK_ROWS);
    let n: usize = jobs.iter().map(|j| j.out.len().div_ceil(rows)).sum();
    scratch::with(&TASKS, n, Task::EMPTY, |tasks| {
        let mut i = 0;
        for (j, job) in jobs.iter_mut().enumerate() {
            let tail = match job.epilogue {
                Epilogue::Store => Tail::Store,
                Epilogue::Add(r) => Tail::Add(r.as_ptr(), r.len()),
                Epilogue::SwiGlu => Tail::SwiGlu,
            };
            for (c, out) in job.out.chunks_mut(rows).enumerate() {
                tasks[i] = Task { job: j, r0: c * rows, out: out.as_mut_ptr(), len: out.len(), tail };
                i += 1;
            }
        }
        let tasks = &*tasks;
        par::for_each_index(par::Pool::for_tokens(1), n, &|i| {
            let t = tasks[i];
            // SAFETY: see `Task`: task `i` alone writes these rows, while `jobs` lives.
            let out = unsafe { std::slice::from_raw_parts_mut(t.out, t.len) };
            let epilogue = match t.tail {
                Tail::Store => Epilogue::Store,
                // SAFETY: the job's residual slice, unchanged and alive for the region.
                Tail::Add(p, len) => Epilogue::Add(unsafe { std::slice::from_raw_parts(p, len) }),
                Tail::SwiGlu => Epilogue::SwiGlu,
            };
            run_task(acts, &kernels[t.job], t.r0, epilogue, out);
        });
    });
    drop(jobs);
}

/// One task: rows `r0..r0 + out.len()` of a job's dots, through its epilogue, into `out`.
fn run_task(acts: &Acts<'_>, [k0, k1]: &[Option<Kernel<'_>>; 2], r0: usize, epilogue: Epilogue<'_>, out: &mut [f32]) {
    let k0 = k0.as_ref().expect("a job has a first weight");
    match epilogue {
        Epilogue::Store => k0.dots(r0, acts, out),
        Epilogue::Add(residual) => {
            k0.dots(r0, acts, out);
            // `residual + y` (IEEE addition commutes: the same bits as before).
            for (v, &r) in out.iter_mut().zip(&residual[r0..]) {
                *v += r;
            }
        }
        Epilogue::SwiGlu => {
            let k1 = k1.as_ref().expect("swiglu takes two weights");
            let mut up = [0.0f32; SWIGLU_CHUNK];
            for (c, out) in out.chunks_mut(SWIGLU_CHUNK).enumerate() {
                let (r, up) = (r0 + c * SWIGLU_CHUNK, &mut up[..out.len()]);
                k0.dots(r, acts, out);
                k1.dots(r, acts, up);
                for (v, &u) in out.iter_mut().zip(up.iter()) {
                    *v = silu_f(*v) * u;
                }
            }
        }
    }
}

/// The activation row of a one-token `x` and its length, checked against every weight;
/// `None` for more than one token (the caller composes the unfused ops).
fn one_token<'x>(ws: &[&Tensor], x: &'x Tensor) -> anyhow::Result<Option<&'x [f32]>> {
    for w in ws {
        if matmul_dims(w, x)?.0 != 1 {
            return Ok(None);
        }
    }
    Ok(Some(x.as_f32()?))
}

fn out_rows(w: &Tensor) -> usize {
    w.n_elems() / w.shape.last().copied().unwrap_or(1).max(1)
}

/// `Backend::matmul_many` for one token; `None` = compose.
pub(super) fn matmul_many(ws: &[&Tensor], x: &Tensor) -> anyhow::Result<Option<Vec<Tensor>>> {
    let Some(xf) = one_token(ws, x)? else { return Ok(None) };
    let mut outs: Vec<Vec<f32>> = ws.iter().map(|w| vec![0.0; out_rows(w)]).collect();
    let jobs = ws
        .iter()
        .zip(outs.iter_mut())
        .map(|(w, out)| Job { weights: std::slice::from_ref(w), epilogue: Epilogue::Store, out })
        .collect();
    if !run(xf, xf.len(), jobs)? {
        return Ok(None);
    }
    Ok(Some(outs.into_iter().map(|o| Tensor::f32(vec![1, o.len()], o)).collect()))
}

/// `Backend::matmul_swiglu` for one token; `None` = compose.
pub(super) fn matmul_swiglu(gate: &Tensor, up: &Tensor, x: &Tensor) -> anyhow::Result<Option<Tensor>> {
    let Some(xf) = one_token(&[gate, up], x)? else { return Ok(None) };
    let n_out = out_rows(gate);
    if out_rows(up) != n_out {
        bail!("matmul_swiglu: gate {:?} vs up {:?}", gate.shape, up.shape);
    }
    let mut out = vec![0.0f32; n_out];
    let ws = [gate, up];
    let jobs = vec![Job { weights: &ws, epilogue: Epilogue::SwiGlu, out: &mut out }];
    Ok(run(xf, xf.len(), jobs)?.then(|| Tensor::f32(vec![1, n_out], out)))
}

/// `Backend::matmul_add` for one token; `None` = compose.
pub(super) fn matmul_add(w: &Tensor, x: &Tensor, residual: &Tensor) -> anyhow::Result<Option<Tensor>> {
    let Some(xf) = one_token(&[w], x)? else { return Ok(None) };
    let r = residual.as_f32()?;
    if r.len() != out_rows(w) {
        return Ok(None);
    }
    let mut out = vec![0.0f32; r.len()];
    let ws = [w];
    let jobs = vec![Job { weights: &ws, epilogue: Epilogue::Add(r), out: &mut out }];
    Ok(run(xf, xf.len(), jobs)?.then(|| Tensor::f32(residual.shape.clone(), out)))
}

/// `n_out` rows of packed `bytes` (GGML type `ggml_id`) · the f32 row `x`, on the
/// f32 row kernel (`RowKernel`: no activation quantization) in one parallel region:
/// the host fallback and reference of the GPU backend's GEMVs.
pub fn row_gemv(ggml_id: u32, bytes: &[u8], x: &[f32], n_out: usize, n_in: usize) -> anyhow::Result<Vec<f32>> {
    let ty = ggml_ty(ggml_id)?;
    ensure!(n_in.is_multiple_of(ty.block_elems), "row gemv: n_in {n_in} is not whole {} blocks", ty.name);
    ensure!(x.len() == n_in, "row gemv: x len {} != n_in {n_in}", x.len());
    let rb = n_in / ty.block_elems * ty.block_bytes;
    ensure!(bytes.len() == n_out * rb, "row gemv: {} bytes != {n_out} rows of {rb}", bytes.len());
    let mut out = vec![0.0f32; n_out];
    let kernels = [[Some(Kernel::Row(RowKernel::new(ty), bytes, rb)), None]];
    let acts = Acts { x, q8k: &[], q8_0: &[], q8_0_sums: &[] };
    run_tasks(&acts, &kernels, vec![Job { weights: &[], epilogue: Epilogue::Store, out: &mut out }]);
    Ok(out)
}

#[cfg(test)]
#[path = "gemv_tests.rs"]
mod tests;
