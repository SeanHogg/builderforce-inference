//! The VNNI decode passes ([`super`]) against the AVX2 pass, the AVX2 1-row tile (the
//! prefill path) and the exact integer dot. Every test returns early (with a note) on a
//! CPU without the variant's features.

use core::arch::x86_64::*;

use super::super::decode_rows::{Avx2, Q1 as RowsQ1, Q8 as RowsQ8, RowsDot};
use super::super::q8::{codes_tile, Codes, Q1_0 as TileQ1_0, Q8_0 as TileQ8_0};
use super::super::KERNELS;
use super::{avx512_vnni, avx_vnni, Avx512Vnni, AvxVnni, Evex, Q1Mask, Q8Vnni, Vex};
use crate::simd::act::{quantize_rows, BlockQ8_0, QK8_0};
use crate::simd::decode_rows::{act_sums, drive, entry, DecodeRows, Format, Pass, PASS_ROWS, Q1_0, Q8_0};
use crate::simd::tests::skip_note;
use crate::simd::Kernels;
use bfi_gguf::{synthetic_blocks, synthetic_floats};

/// Row counts around the 8-row pass (tails).
const ROW_COUNTS: [usize; 7] = [1, 2, 7, 8, 9, 17, 33];

/// Edge f16 scales every 7th weight block gets: zero, the smallest subnormal, `−1`, the
/// largest finite.
const EDGE_SCALES: [u16; 4] = [0x0000, 0x0001, 0xBC00, 0x7BFF];

/// Code-byte patterns, by byte index (`None`: keep the generator's random byte).
/// `0x80` / `0x7F` / `0x81` are the `Q8_0` codes `−128` / `127` / `−127`; for `Q1_0`
/// `0xFF` / `0x00` are all-ones / all-zeros bits.
const CODES: [fn(usize) -> Option<u8>; 7] = [
    |_| None,
    |_| Some(0x80),
    |_| Some(0x7F),
    |_| Some(0x81),
    |_| Some(0xFF),
    |_| Some(0x00),
    |k| Some([0x7F, 0x80][k % 2]),
];

/// Activation-byte patterns over the full int8 range, `−128` included (for the dot-level
/// exactness check).
const ALL_ACTS: [fn(usize, u8) -> i8; 5] = [
    |_, r| r as i8,
    |_, _| -128,
    |_, _| 127,
    |_, _| -127,
    |k, _| [127, -128][k % 2],
];

/// `n` blocks of `fmt` (seeded), every 7th with an edge scale, code bytes from `code`.
fn blocks(fmt: &Format, n: usize, seed: u32, code: fn(usize) -> Option<u8>) -> Vec<u8> {
    let mut w = synthetic_blocks(fmt.type_id, n, seed).expect("synthetic blocks");
    for (j, blk) in w.chunks_exact_mut(fmt.block_bytes).enumerate() {
        if j % 7 == 3 {
            blk[fmt.scale..fmt.scale + 2].copy_from_slice(&EDGE_SCALES[j % EDGE_SCALES.len()].to_le_bytes());
        }
        for (k, q) in blk[fmt.codes..].iter_mut().enumerate() {
            *q = code(k).unwrap_or(*q);
        }
    }
    w
}

/// `n` activation blocks from the real quantizer (so every byte is in `±127`), block 2
/// with a zero scale; `edge` then overrides the bytes: `0` keeps them, `1` all `127`,
/// `2` all `−127`, `3` alternating `±127`.
fn quantized_acts(n: usize, seed: u32, edge: usize) -> Vec<BlockQ8_0> {
    let mut xs: Vec<BlockQ8_0> = quantize_rows(&synthetic_floats(n * QK8_0, seed), 1, n * QK8_0);
    for (i, x) in xs.iter_mut().enumerate() {
        if i == 2 {
            x.d = 0.0;
        }
        for (k, q) in x.qs.iter_mut().enumerate() {
            *q = match edge {
                1 => 127,
                2 => -127,
                3 => [127, -127][k % 2],
                _ => *q,
            };
        }
    }
    xs
}

/// `P`'s pass over all rows through the driver (8 at a time, the tail rule), as bits.
/// SAFETY (caller): the CPU has `P`'s features.
unsafe fn run<P: Pass<Act = BlockQ8_0>>(rows: &[u8], n_rows: usize, xs: &[BlockQ8_0], ysum: &[i32]) -> Vec<u32> {
    let mut out = vec![f32::NAN; n_rows];
    // SAFETY: the caller guarantees the features; `drive` hands the pass its shape.
    drive(P::FORMAT, rows, xs, ysum, &mut out, &|r, ys, x| unsafe { P::pass(r, ys, x) });
    out.iter().map(|v| v.to_bits()).collect()
}

/// The AVX2 1-row tile `C` at width 1 per row (the prefill path), as bits.
fn tiled<C: Codes>(rows: &[u8], n_rows: usize, xs: &[BlockQ8_0]) -> Vec<u32> {
    let rb = rows.len() / n_rows;
    rows.chunks_exact(rb)
        .map(|row| {
            let mut y = [0.0f32];
            // SAFETY: the callers run only after `available()` (implied by the variants).
            unsafe { codes_tile::<C, 1>(row, xs, xs.len(), &mut y) };
            y[0].to_bits()
        })
        .collect()
}

/// `V`'s pass equals the AVX2 pass `A` and the AVX2 tile `C` bit for bit on every code
/// pattern, activations from the quantizer (`±127` edges included), row counts around
/// the pass and short / long rows.
fn assert_pass_equals_avx2<V, A, C>(fmt: &Format, name: &str)
where
    V: Pass<Act = BlockQ8_0>,
    A: Pass<Act = BlockQ8_0>,
    C: Codes,
{
    let mut seed = 0x0B5E_u32;
    for (c, &code) in CODES.iter().enumerate() {
        for edge in 0..4 {
            for nb in [1, 5, 40] {
                for n_rows in ROW_COUNTS {
                    seed = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
                    let rows = blocks(fmt, n_rows * nb, seed, code);
                    let xs = quantized_acts(nb * fmt.subs, seed ^ 0xA5A5, edge);
                    let mut ysum = vec![0i32; xs.len()];
                    act_sums(&xs, &mut ysum);
                    let ysum: &[i32] = if fmt.sums { &ysum } else { &[] };
                    let case = format!("{name}: codes #{c}, acts #{edge}, {nb} blocks, {n_rows} rows");
                    // SAFETY: the caller detected `V`'s features (a superset of `A`'s).
                    let (v, a) = unsafe { (run::<V>(&rows, n_rows, &xs, ysum), run::<A>(&rows, n_rows, &xs, ysum)) };
                    assert_eq!(v, a, "{case}: VNNI pass vs AVX2 pass");
                    assert_eq!(v, tiled::<C>(&rows, n_rows, &xs), "{case}: VNNI pass vs AVX2 tile");
                }
            }
        }
    }
}

/// `$name::<R>`: `R::dots` on eight 32-byte code rows (codes at byte 0) and one
/// activation vector, compiled with `$features` on.
macro_rules! dots_with {
    ($name:ident, $features:literal) => {
        /// SAFETY (caller): the CPU has the features.
        #[target_feature(enable = $features)]
        unsafe fn $name<R: RowsDot>(rows: &[[u8; QK8_0]; PASS_ROWS], y: &[i8; QK8_0], ysum: i32) -> [i32; PASS_ROWS] {
            let ptr: [*const u8; PASS_ROWS] = core::array::from_fn(|r| rows[r].as_ptr());
            let mut out = [0i32; PASS_ROWS];
            // SAFETY: every row holds 32 readable bytes at 0; `y` and `out` are 32 bytes.
            unsafe {
                let v = R::dots(&ptr, 0, _mm256_loadu_si256(y.as_ptr().cast()), ysum);
                _mm256_storeu_si256(out.as_mut_ptr().cast(), v);
            }
            out
        }
    };
}

dots_with!(dots_vex, "avx2,fma,f16c,avxvnni");
dots_with!(dots_evex, "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni");

/// The exact `Σ w·y` of each row's codes (`Q8_0`: signed bytes; `Q1_0`: the first 4
/// bytes' bits, `+1` set / `−1` clear).
fn exact(fmt: &Format, rows: &[[u8; QK8_0]; PASS_ROWS], y: &[i8; QK8_0]) -> [i32; PASS_ROWS] {
    core::array::from_fn(|r| {
        (0..QK8_0)
            .map(|k| {
                let w = if fmt.sums {
                    if (rows[r][k / 8] >> (k % 8)) & 1 != 0 { 1 } else { -1 }
                } else {
                    i32::from(rows[r][k] as i8)
                };
                w * i32::from(y[k])
            })
            .sum()
    })
}

/// Every dot `dots` gives for `fmt` is the exact integer dot, on every code pattern and
/// every activation pattern over the whole int8 range (`−128` included).
type DotsFn<'a> = &'a dyn Fn(&[[u8; QK8_0]; PASS_ROWS], &[i8; QK8_0], i32) -> [i32; PASS_ROWS];

fn assert_dots_exact(fmt: &Format, name: &str, dots: DotsFn<'_>) {
    for (c, &code) in CODES.iter().enumerate() {
        for (m, &act) in ALL_ACTS.iter().enumerate() {
            for seed in 1..9u32 {
                let random = synthetic_blocks(Q8_0.type_id, PASS_ROWS + 1, seed * 7919).expect("synthetic blocks");
                let byte = |b: usize, k: usize| random[b * Q8_0.block_bytes + Q8_0.codes + k];
                let rows: [[u8; QK8_0]; PASS_ROWS] =
                    core::array::from_fn(|r| core::array::from_fn(|k| code(k).unwrap_or(byte(r, k))));
                let y: [i8; QK8_0] = core::array::from_fn(|k| act(k, byte(PASS_ROWS, k)));
                let ysum: i32 = y.iter().map(|&v| i32::from(v)).sum();
                let ysum = if fmt.sums { ysum } else { 0 };
                assert_eq!(dots(&rows, &y, ysum), exact(fmt, &rows, &y), "{name}: codes #{c}, acts #{m}, seed {seed}");
            }
        }
    }
}

#[test]
fn avx_vnni_q8_0_dots_are_the_exact_integer_dot() {
    if !avx_vnni() {
        skip_note("AVX-VNNI not detected; VNNI dot test skipped");
        return;
    }
    // SAFETY: AVX-VNNI (and AVX2 + FMA + F16C) were detected.
    assert_dots_exact(&Q8_0, "avxvnni q8_0", &|r, y, s| unsafe { dots_vex::<Q8Vnni<Vex>>(r, y, s) });
}

#[test]
fn avx512_vnni_q8_0_and_q1_0_dots_are_the_exact_integer_dot() {
    if !avx512_vnni() {
        skip_note("AVX-512 VNNI/BW/VL not detected; VNNI dot test skipped");
        return;
    }
    // SAFETY: AVX-512 F/BW/VL/VNNI (and AVX2 + FMA + F16C) were detected.
    assert_dots_exact(&Q8_0, "avx512vnni q8_0", &|r, y, s| unsafe { dots_evex::<Q8Vnni<Evex>>(r, y, s) });
    assert_dots_exact(&Q1_0, "avx512vnni q1_0", &|r, y, s| unsafe { dots_evex::<Q1Mask>(r, y, s) });
}

#[test]
fn regression_avx_vnni_q8_0_pass_equals_the_avx2_pass_and_tile_bit_for_bit() {
    if !avx_vnni() {
        skip_note("AVX-VNNI not detected; VNNI pass test skipped");
        return;
    }
    assert_pass_equals_avx2::<AvxVnni<Q8Vnni<Vex>>, Avx2<RowsQ8>, TileQ8_0>(&Q8_0, "avxvnni q8_0");
}

#[test]
fn regression_avx512_vnni_passes_equal_the_avx2_passes_and_tiles_bit_for_bit() {
    if !avx512_vnni() {
        skip_note("AVX-512 VNNI/BW/VL not detected; VNNI pass test skipped");
        return;
    }
    assert_pass_equals_avx2::<Avx512Vnni<Q8Vnni<Evex>>, Avx2<RowsQ8>, TileQ8_0>(&Q8_0, "avx512vnni q8_0");
    assert_pass_equals_avx2::<Avx512Vnni<Q1Mask>, Avx2<RowsQ1>, TileQ1_0>(&Q1_0, "avx512vnni q1_0");
}

#[test]
fn the_avx512_vnni_q1_0_entry_passes_the_shared_decode_rows_checks() {
    if !avx512_vnni() {
        skip_note("AVX-512 VNNI/BW/VL not detected; VNNI decode-rows test skipped");
        return;
    }
    // SAFETY: the table below is used only now that AVX-512 F/BW/VL/VNNI were detected.
    static ROWS: [DecodeRows; 1] = [unsafe { entry::<Avx512Vnni<Q1Mask>>() }];
    let k = Kernels {
        level: KERNELS.level,
        dot_f32: KERNELS.dot_f32,
        axpy: KERNELS.axpy,
        rows: KERNELS.rows,
        tiles: KERNELS.tiles,
        decode_rows: &ROWS,
    };
    // Vs the scalar reference on every input (`−128` activations included), vs the AVX2
    // tile in the quantizer's range.
    crate::simd::decode_rows_tests::assert_decode_rows_match_reference(&k);
}
