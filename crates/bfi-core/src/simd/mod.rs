//! The CPU backend's hot loops — the f32 dot product, `y += w·x`, the packed row dots
//! over f32 activations, and the integer tile kernels over quantized activations —
//! behind one dispatch table per SIMD level.
//!
//! The level is chosen ONCE per process ([`level`]): AVX2+FMA on x86_64 when the CPU
//! has it ([`x86`]; its decode passes on AVX-512 VNNI or AVX-VNNI when present), NEON on
//! aarch64 (baseline there; `sdot` when the CPU has `dotprod`, [`neon`]), SIMD128 on
//! wasm32 built with `+simd128` ([`wasm`]), else the scalar references in this file.
//! `BFI_SIMD=scalar` forces the scalar table natively (A/B timing, debugging).
//!
//! Two kinds of packed-weight kernel:
//! - `rows` ([`RowDot`]): one packed row · f32 activations. The scalar and wasm tables.
//! - `tiles` ([`QuantDot`]): the AVX2 and NEON tables quantize each activation row once
//!   per matmul ([`act`]: `Q8_K` for the K-quants, `Q8_0` for `Q8_0` / `Q1_0`) and dot
//!   it in integers, ggml's `vec_dot_*_q8_*` scheme. A tile unpacks each weight block
//!   ONCE and dots it against up to `max_tokens` activation rows.
//! - [`layout`]: weights stored as interleaved 16-row groups, with their one-token kernels.
//! - `decode_rows` ([`mod@decode_rows`]): the one-token kernel of the x86 and NEON
//!   tables for `Q1_0` and `Q8_0`, eight rows per pass so each activation load and
//!   reduction is shared. The other types decode on their 1-row tile.
//!
//! Numerics: the scalar table is bit-for-bit what `cpu.rs` ran before this module
//! grew native SIMD. The `rows` kernels agree with it to float rounding (≤ 1e-5
//! relative); `axpy` is one fused multiply-add per element in every native table, so
//! those agree bit for bit; the scalar and wasm32 ones, which cannot count on the
//! instruction, multiply, then add, and agree with each other. The `tiles`
//! kernels see 8-bit activations, so they agree with the f32 path to the activation
//! quantization step (`|x − d·q| ≤ d/2` per element), and with the f32 dot of the
//! dequantized activations to float rounding. Inside a tile every token runs the same
//! float operations in the same order whatever the tile width, so a token's result is
//! bit-identical in a 1-token (decode) and an n-token (prefill) call. On wasm32 +
//! simd128 the f32 dot and the `Q1_0` row dot equal their lane-order scalar twins
//! ([`lanes`]) bit for bit, as before. Every table is deterministic, so results never
//! depend on the thread count.

use std::sync::OnceLock;

use bfi_gguf::{vec_dot_q1_0, TYPE_Q1_0};

pub(crate) mod act;
#[macro_use]
pub(crate) mod tile;
pub(crate) use tile::tile_width;
mod lanes;
pub(crate) mod layout;
// Read by the decode-rows passes (and on x86_64 the attention's own key prefetch).
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) mod ahead;
pub(crate) mod decode_step;
// The driver is called where a decode-rows table exists (x86_64, aarch64).
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) mod decode_rows;
#[cfg(test)]
// The table checks run where a decode-rows table exists (x86_64, aarch64).
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
mod decode_rows_tests;
#[cfg(test)]
// As `decode_rows_tests`.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
mod kernel_cases;
#[cfg(test)]
// As `decode_rows_tests`.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
mod k_tile_tests;
pub(crate) mod repack;
pub(crate) mod prefill;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod attn_rows;
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) mod expf;
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) mod wide;
#[cfg(test)]
pub(crate) mod gmacs_tests;
#[cfg(test)]
mod prefill_tests;
#[cfg(test)]
mod expand_tests;
#[cfg(test)]
mod panel_tests;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tile_tests;
#[cfg(test)]
// The table checks run where an integer table exists (x86_64, aarch64).
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
mod saturation_tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(all(test, target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_tests;
#[cfg(target_arch = "x86_64")]
mod x86;

/// `Q1_0` block: f16 scale + 16 bytes of sign bits for 128 weights (sizes from `bfi_gguf`).
use bfi_gguf::{BLOCK_Q1_0_BYTES as Q1_0_BLOCK_BYTES, QK1_0 as Q1_0_BLOCK_ELEMS};

/// Which kernel table this process runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    Scalar,
    Simd128,
    Avx2Fma,
    Neon,
}

impl SimdLevel {
    pub fn name(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Simd128 => "simd128",
            SimdLevel::Avx2Fma => "avx2-fma",
            SimdLevel::Neon => "neon",
        }
    }
}

/// A packed weight row · f32 activations (`row` = whole blocks of one GGML type).
pub type RowDot = fn(&[u8], &[f32]) -> f32;

/// One packed weight row · `out.len()` quantized activation rows: `out[t]` is the dot
/// with token `t`, whose blocks are `xs[t·stride ..][..blocks in row]`.
/// `1 ≤ out.len() ≤` the entry's `max_tokens`.
pub type TileFn<B> = fn(row: &[u8], xs: &[B], stride: usize, out: &mut [f32]);

/// A [`repack`]ed group of 8 rows · `out.len()` activation rows (laid out as for
/// [`TileFn`]): `out[t][r]` is row `r`'s dot with token `t`, equal bit for bit to the
/// 1-row tile's result for that row and token. `1 ≤ out.len() ≤` the group's `max_tokens`.
pub type GroupFn<B> =
    fn(packed: &[u8], xs: &[B], stride: usize, out: &mut [[f32; repack::GROUP_ROWS]]);

/// The interleaved-rows kernel of a type and the repack that feeds it (prefill only).
pub(crate) struct GroupDot<B: 'static> {
    pub repack: repack::RepackFn,
    pub dot: GroupFn<B>,
    /// Repacked bytes per activation block (the layout's group block).
    pub group_bytes: usize,
    /// Fewest prefill tokens for which repacking beats the 1-row tiles (measured).
    pub min_tokens: usize,
    /// Widest token tile the group kernel takes.
    pub max_tokens: usize,
}

impl<B> Clone for GroupDot<B> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<B> Copy for GroupDot<B> {}

/// A tile kernel and the activation format it consumes, with the type's group kernel
/// over interleaved rows. Only the native SIMD tables have tiles.
#[derive(Clone, Copy)]
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) enum QuantTile {
    Q8K(TileFn<act::BlockQ8K>, GroupDot<act::BlockQ8K>),
    Q8_0(TileFn<act::BlockQ8_0>, GroupDot<act::BlockQ8_0>),
}

/// The integer kernel of one GGML weight type.
pub(crate) struct QuantDot {
    pub type_id: u32,
    pub tile: QuantTile,
    /// Widest tile (activation rows per call) the kernel takes.
    pub max_tokens: usize,
}

/// One SIMD level's kernels, keyed by GGML type id. A type in `tiles` runs the integer
/// path; else its `rows` kernel; else its registry `vec_dot` (or dequant) block by block.
pub(crate) struct Kernels {
    pub level: SimdLevel,
    pub dot_f32: fn(&[f32], &[f32]) -> f32,
    pub axpy: fn(&mut [f32], f32, &[f32]),
    pub rows: &'static [(u32, RowDot)],
    pub tiles: &'static [QuantDot],
    /// One-token kernels over several rows at once ([`mod@decode_rows`]), keyed by format. A
    /// decode (`cpu::gemv`) runs a type's entry here instead of its tile at width 1;
    /// both give the same bits.
    pub decode_rows: &'static [decode_rows::DecodeRows],
    /// The kernels of [`decode_step::DecodeStep::Stream`] and its hinted form, keyed by type and
    /// step.
    pub decode_streams: &'static [(u32, decode_step::DecodeStep, decode_step::StepKernel)],
    /// The ways a decode may run each type ([`decode_step`]), its default first; a type not
    /// listed has only its tile. All give the same bits.
    pub decode_steps: &'static [(u32, &'static [decode_step::DecodeStep])],
}

static SCALAR: Kernels = Kernels {
    level: SimdLevel::Scalar,
    dot_f32: scalar_dot_f32,
    axpy: scalar_axpy,
    rows: &[(TYPE_Q1_0, scalar_dot_q1_0_row)],
    tiles: &[],
    decode_rows: &[],
    decode_streams: &[],
    decode_steps: &[],
};

/// The scalar reference table (what `BFI_SIMD=scalar` selects).
pub(crate) fn scalar_kernels() -> &'static Kernels {
    &SCALAR
}

/// The best table this CPU runs, or the scalar one when `force_scalar`.
fn select(force_scalar: bool) -> &'static Kernels {
    if force_scalar {
        scalar_kernels()
    } else {
        best()
    }
}

#[cfg(target_arch = "x86_64")]
fn best() -> &'static Kernels {
    if x86::available() {
        x86::best()
    } else {
        &SCALAR
    }
}

#[cfg(target_arch = "aarch64")]
fn best() -> &'static Kernels {
    neon::best()
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn best() -> &'static Kernels {
    &wasm::KERNELS
}

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
fn best() -> &'static Kernels {
    &SCALAR
}

/// Every table this CPU can run.
#[cfg(test)]
pub(crate) fn detected_tables() -> Vec<&'static Kernels> {
    let mut tables = vec![scalar_kernels()];
    #[cfg(target_arch = "x86_64")]
    tables.extend(x86::detected());
    #[cfg(target_arch = "aarch64")]
    tables.extend(neon::detected());
    tables
}

/// Whether a `BFI_SIMD` value forces the scalar table.
fn forces_scalar(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("scalar"))
}

fn kernels() -> &'static Kernels {
    static ACTIVE: OnceLock<&'static Kernels> = OnceLock::new();
    ACTIVE.get_or_init(|| select(forces_scalar(std::env::var("BFI_SIMD").ok().as_deref())))
}

/// The SIMD level every dispatcher here runs.
pub fn level() -> SimdLevel {
    kernels().level
}

/// `Σ a[i]·b[i]` over the shorter of the two slices.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    (kernels().dot_f32)(a, b)
}

/// `out[i] += w · x[i]` (attention's value accumulation, the gated delta net's update),
/// fused in the native tables only.
#[inline]
pub fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
    (kernels().axpy)(out, w, x)
}

/// Dot of one packed `Q1_0` row (`n` blocks of 18 bytes) with `x` (`n · 128` floats),
/// through the active table (test-only: the matmul reaches it via [`row_dot`]).
#[cfg(test)]
fn dot_q1_0_row(row: &[u8], x: &[f32]) -> f32 {
    row_dot(TYPE_Q1_0).unwrap_or(scalar_dot_q1_0_row)(row, x)
}

/// The active row kernel for GGML type `type_id`, if this level has one.
pub fn row_dot(type_id: u32) -> Option<RowDot> {
    kernels().rows.iter().find(|(id, _)| *id == type_id).map(|&(_, f)| f)
}

/// The active integer tile kernel for GGML type `type_id`, if this level has one.
pub(crate) fn quant_dot(type_id: u32) -> Option<&'static QuantDot> {
    kernels().tiles.iter().find(|q| q.type_id == type_id)
}

/// The active table's multi-row decode entry for GGML type `type_id`, if this level has one.
#[cfg(test)]
pub(crate) fn decode_rows(type_id: u32) -> Option<&'static decode_rows::DecodeRows> {
    kernels().decode_rows.iter().find(|d| d.format.type_id == type_id)
}

/// Dequantize the whole packed `row` (whole blocks of `ty`) into a per-thread scratch
/// row (reused, never allocated per call), then ONE active-table `dot_f32` with `x`.
/// Bit for bit the pre-port row path ("dequant into a row Vec, then dot"); the matmul's
/// no-`vec_dot` fallback and wasm's K-quant rows both run it.
pub(crate) fn dequant_dot(ty: &bfi_gguf::GgmlType, row: &[u8], x: &[f32]) -> f32 {
    thread_local! {
        static ROW: std::cell::Cell<Vec<f32>> = const { std::cell::Cell::new(Vec::new()) };
    }
    debug_assert_eq!(row.len() % ty.block_bytes, 0);
    let n = row.len() / ty.block_bytes * ty.block_elems;
    crate::scratch::with(&ROW, n, 0.0, |buf| {
        bfi_gguf::dequant_tensor(ty, row, buf).expect("whole blocks");
        dot_f32(buf, x)
    })
}

/// The sequential reference (what `cpu.rs` computed before this module existed).
pub(crate) fn scalar_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub(crate) fn scalar_axpy(out: &mut [f32], w: f32, x: &[f32]) {
    for (o, v) in out.iter_mut().zip(x) {
        *o += w * v;
    }
}

/// The sequential reference: bfi-gguf's per-block `vec_dot_q1_0`, summed block by block.
pub(crate) fn scalar_dot_q1_0_row(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % Q1_0_BLOCK_BYTES, 0);
    let mut s = 0.0f32;
    for (b, blk) in row.chunks_exact(Q1_0_BLOCK_BYTES).enumerate() {
        s += vec_dot_q1_0(blk, &x[b * Q1_0_BLOCK_ELEMS..(b + 1) * Q1_0_BLOCK_ELEMS]);
    }
    s
}

/// `SIGN_FLIP[byte][k]`: `0` when bit `k` of `byte` is set (weight `+d`), the f32 sign
/// bit when clear (`-d`). XOR-ing an activation with it is exact negation, so
/// `Σ (y ^ flip)` is `Σ_set y − Σ_clear y` with no branch.
#[cfg_attr(
    not(any(test, all(target_arch = "wasm32", target_feature = "simd128"))),
    allow(dead_code)
)]
static SIGN_FLIP: [[u32; 8]; 256] = build_sign_flip();

const fn build_sign_flip() -> [[u32; 8]; 256] {
    let mut t = [[0u32; 8]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut k = 0;
        while k < 8 {
            if (byte >> k) & 1 == 0 {
                t[byte][k] = 0x8000_0000;
            }
            k += 1;
        }
        byte += 1;
    }
    t
}
