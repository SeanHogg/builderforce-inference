//! How far each integer prefill kernel is from this CPU's limit, in GMAC/s on one thread
//! (`cargo test --release -p bfi-core time_prefill_gmacs -- --ignored --nocapture`):
//!
//! - **port limit**: each byte dot of the CPU's tables on registers only, every
//!   accumulator independent.
//! - **L1**: a kernel over one repacked group and one tile of activations, all of it in
//!   L1. Limit → L1 is what the tile loses (loads, scales, folds, register spills).
//! - **matmul**: `CpuBackend::matmul_q` at a prefill's size, sequential. L1 → matmul is
//!   quantizing, repacking (both timed on their own, in ms), cache misses and stores.

use std::hint::black_box;
use std::time::Instant;

use super::act::{quantize_rows, quantize_rows_into, BlockQ8K, BlockQ8_0};
use super::repack::GROUP_ROWS;
use super::wide::{panel, PanelBlock, WideGroup, WIDE_ROWS, WIDE_TOKENS};
use super::{prefill, quant_dot, GroupDot, QuantTile};
use crate::{Backend, CpuBackend, DType, Tensor};
use bfi_gguf::{lookup_type, synthetic_blocks, synthetic_floats, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};

/// Weights per row of the L1 case.
const L1_IN: usize = 256;

/// Median GMAC/s of 9 samples of `calls` calls of `f`, each `macs` multiply-adds.
pub(super) fn gmacs(macs: usize, calls: usize, f: impl FnMut()) -> f64 {
    macs as f64 / seconds(calls, f) / 1e9
}

/// Median seconds per call of `f` over 9 samples of `calls` calls.
pub(crate) fn seconds(calls: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut v: Vec<f64> = (0..9)
        .map(|_| {
            let t0 = Instant::now();
            for _ in 0..calls {
                f();
            }
            t0.elapsed().as_secs_f64() / calls as f64
        })
        .collect();
    v.sort_by(f64::total_cmp);
    v[4]
}

fn l1_group<B: PanelBlock>(type_id: u32, g: &GroupDot<B>, wide: Option<&WideGroup>) -> (f64, Option<f64>) {
    let ty = lookup_type(type_id).unwrap();
    let row = L1_IN / ty.block_elems * ty.block_bytes;
    let w = synthetic_blocks(type_id, WIDE_ROWS * L1_IN / ty.block_elems, 5).unwrap();
    let rows: Vec<&[u8]> = w.chunks_exact(row).collect();
    let stride = L1_IN / B::ELEMS;
    let xs = quantize_rows::<B>(&synthetic_floats(WIDE_TOKENS * L1_IN, 6), WIDE_TOKENS, L1_IN);

    let mut packed = vec![0u8; stride * g.group_bytes];
    (g.repack)(&rows[..GROUP_ROWS], &mut packed);
    let mut out = vec![[0.0f32; GROUP_ROWS]; g.max_tokens];
    let narrow = gmacs(GROUP_ROWS * L1_IN * g.max_tokens, 20_000, || (g.dot)(black_box(&packed), black_box(&xs), stride, black_box(&mut out)));

    let wide = wide.map(|g| {
        let mut buf = vec![0u8; stride * g.group_bytes + 64];
        let pad = buf.as_ptr().align_offset(64);
        let packed = &mut buf[pad..pad + stride * g.group_bytes];
        (g.repack)(&rows, packed);
        let mut words = vec![0u32; xs.len() * B::WORDS];
        panel(&xs, stride, &mut words);
        let mut out = [[0.0f32; WIDE_ROWS]; WIDE_TOKENS];
        gmacs(WIDE_ROWS * L1_IN * WIDE_TOKENS, 20_000, || (g.dot)(black_box(packed), black_box(&words), black_box(&mut out)))
    });
    (narrow, wide)
}

/// Milliseconds to repack `w` (rows of `row` bytes) in the layout the level's prefill
/// reads, and to quantize `x` (`[tokens, n_in]`), panels included.
fn packing<B: PanelBlock>(g: &GroupDot<B>, wide: Option<&WideGroup>, (w, row): (&[u8], usize), (x, n_in): (&[f32], usize)) -> (f64, f64) {
    let (repack, group_bytes, n) = wide.map_or((g.repack, g.group_bytes, GROUP_ROWS), |g| (g.repack, g.group_bytes, WIDE_ROWS));
    let rows: Vec<&[u8]> = w.chunks_exact(row).collect();
    let (stride, tokens) = (n_in / B::ELEMS, x.len() / n_in);
    // One task's rows at a time, as the matmul repacks them.
    let mut packed = vec![0u8; 64 / n * stride * group_bytes];
    let repack = seconds(3, || {
        for (i, rows) in rows.chunks_exact(n).enumerate() {
            let at = i % (64 / n) * stride * group_bytes;
            repack(black_box(rows), &mut packed[at..at + stride * group_bytes]);
        }
    });
    let mut xs = vec![B::ZERO; tokens * stride];
    let mut words = vec![0u32; if wide.is_some() { xs.len() * B::WORDS } else { 0 }];
    let quantize = crate::with_sequential(|| {
        seconds(3, || {
            quantize_rows_into(black_box(x), tokens, n_in, &mut xs);
            for (xs, out) in xs.chunks(WIDE_TOKENS * stride).zip(words.chunks_mut(WIDE_TOKENS * stride * B::WORDS)) {
                panel(xs, stride, out);
            }
        })
    });
    (repack * 1e3, quantize * 1e3)
}

#[test]
#[ignore]
fn time_prefill_gmacs() {
    for (name, limit) in port::limits() {
        println!("port limit ({name}): {limit:.0} GMAC/s on one thread");
    }
    println!("| type | 8-row group, L1 | 16-row group, L1 | matmul 1024x1024 x 512 tokens | its ms | repack ms | quantize ms |");
    println!("|---|---|---|---|---|---|---|");
    for (type_id, kind) in [(TYPE_Q8_0, DType::Q8_0), (TYPE_Q1_0, DType::Q1_0), (TYPE_Q4_K, DType::Q4_K), (TYPE_Q5_K, DType::Q5_K), (TYPE_Q6_K, DType::Q6_K)] {
        let Some(q) = quant_dot(type_id) else { continue };
        let wide = prefill::wide(type_id);
        let (narrow, wide) = match &q.tile {
            QuantTile::Q8K(_, g) => l1_group::<BlockQ8K>(type_id, g, wide),
            QuantTile::Q8_0(_, g) => l1_group::<BlockQ8_0>(type_id, g, wide),
        };
        let (n, tokens) = (1024usize, 512usize);
        let bytes = synthetic_blocks(type_id, n * n / lookup_type(type_id).unwrap().block_elems, 7).unwrap();
        let w = CpuBackend.upload_quant(&[n, n], kind, &bytes).unwrap();
        let floats = synthetic_floats(tokens * n, 8);
        let (rows, acts) = ((&bytes[..], bytes.len() / n), (&floats[..], n));
        let (repack, quantize) = match &q.tile {
            QuantTile::Q8K(_, g) => packing::<BlockQ8K>(g, prefill::wide(type_id), rows, acts),
            QuantTile::Q8_0(_, g) => packing::<BlockQ8_0>(g, prefill::wide(type_id), rows, acts),
        };
        let x = Tensor::f32(vec![tokens, n], floats);
        let full = crate::with_sequential(|| gmacs(n * n * tokens, 3, || drop(black_box(CpuBackend.matmul_q(&w, &x).unwrap()))));
        let ms = (n * n * tokens) as f64 / full / 1e6;
        println!("| {kind:?} | {narrow:.0} | {} | {full:.0} | {ms:.2} | {repack:.3} | {quantize:.3} |", wide.map_or("-".into(), |g| format!("{g:.0}")));
    }
}

/// Dots per call of the port-limit loops, and their independent accumulators.
const DOTS: usize = 16 * 12 * 24;

#[cfg(target_arch = "x86_64")]
mod port {
    use super::*;
    use core::arch::x86_64::*;

    pub fn limits() -> Vec<(&'static str, f64)> {
        let mut all = Vec::new();
        // SAFETY (every closure): its features are detected just before.
        if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512f") {
            all.push(("vpdpbusd zmm", gmacs(64 * DOTS, 2000, || unsafe { vnni512() })));
        }
        if is_x86_feature_detected!("avxvnni") {
            all.push(("vpdpbusd ymm", gmacs(32 * DOTS, 2000, || unsafe { vnni256() })));
        }
        if is_x86_feature_detected!("avx2") {
            // Q8_0 needs i32 sums; the smaller codes sum in i16.
            all.push(("vpmaddubsw + vpmaddwd ymm, i32 sums", gmacs(32 * DOTS, 2000, || unsafe { madd_i32() })));
            all.push(("vpmaddubsw ymm, i16 sums", gmacs(32 * DOTS, 2000, || unsafe { madd_i16() })));
        }
        all
    }

    /// [`DOTS`] steps `$s = $step` over `$accs` accumulators, a divisor of it (what the register file holds
    /// beside the operands).
    macro_rules! port_loop {
        ($name:ident, $features:literal, $accs:literal, $zero:ident, $set:ident, |$s:ident, $a:ident, $b:ident| $step:expr) => {
            #[target_feature(enable = $features)]
            fn $name() {
                let ($a, $b) = ($set(black_box(3)), $set(black_box(5)));
                let mut sums = [$zero(); $accs];
                for _ in 0..DOTS / $accs {
                    for s in &mut sums {
                        let $s = *s;
                        *s = $step;
                    }
                }
                black_box(sums);
            }
        };
    }
    port_loop!(vnni512, "avx512f,avx512vnni", 16, _mm512_setzero_si512, _mm512_set1_epi8, |s, a, b| _mm512_dpbusd_epi32(s, a, b));
    port_loop!(vnni256, "avx2,avxvnni", 12, _mm256_setzero_si256, _mm256_set1_epi8, |s, a, b| _mm256_dpbusd_avx_epi32(s, a, b));
    // The sum is an operand too: a product of constants would be computed once.
    port_loop!(madd_i32, "avx2", 12, _mm256_setzero_si256, _mm256_set1_epi8, |s, a, b| _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(a, s), b)));
    port_loop!(madd_i16, "avx2", 12, _mm256_setzero_si256, _mm256_set1_epi8, |s, a, _b| _mm256_add_epi16(s, _mm256_maddubs_epi16(a, s)));
}

#[cfg(target_arch = "aarch64")]
mod port {
    use super::*;

    pub fn limits() -> Vec<(&'static str, f64)> {
        super::super::neon::port_tests::port_dots(DOTS / 16).map(|(macs, f)| ("smmla, or sdot without i8mm", gmacs(macs, 2000, f))).into_iter().collect()
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod port {
    pub fn limits() -> Vec<(&'static str, f64)> {
        Vec::new()
    }
}
