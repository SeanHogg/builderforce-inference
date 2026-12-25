//! Tests of the decode-rows driver, plus the shared "decode rows vs scalar reference
//! and vs the 1-row tile" checks (`Q1_0`, `Q8_0`) the per-arch modules
//! ([`super::x86`], [`super::neon`]) run on their tables.

use super::act::{ActBlock, BlockQ8_0, QK8_0};
use super::decode_rows::{act_sums, drive, pack_scales, DecodeActs, Format, RowsFn, PASS_ROWS, Q1_0, Q8_0};
use super::{Kernels, QuantTile, TileFn, Q1_0_BLOCK_BYTES};
use bfi_gguf::{synthetic_blocks, TYPE_Q1_0, TYPE_Q8_0};

/// `Q1_0` sub-blocks per block.
const SUBS: usize = Q1_0.subs;

/// xorshift64: deterministic test bytes.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 24) as u8
    }
}

#[derive(Clone, Copy, Debug)]
enum Bits {
    Random,
    AllOnes,
    AllZeros,
    Alternating,
}

/// `Q8_0` weight codes.
#[derive(Clone, Copy, Debug)]
enum Codes {
    /// Any int8, `−128` included.
    Random,
    Max,
    Min,
    Zero,
    /// `127` and `−128` interleaved.
    Extremes,
}

#[derive(Clone, Copy, Debug)]
enum Acts {
    /// Any int8, `−128` included.
    Random,
    /// The quantizer's range, `−127..=127`.
    Quantized,
    Max,
    Min,
    /// `127` and `−128` interleaved.
    Extremes,
}

impl Acts {
    /// Whether every byte is in the quantizer's `±127` (what the sign-trick byte dots
    /// are exact on).
    fn quantizer_range(self) -> bool {
        matches!(self, Acts::Quantized | Acts::Max)
    }
}

const ACTS: [Acts; 5] = [Acts::Random, Acts::Quantized, Acts::Max, Acts::Min, Acts::Extremes];

/// Row counts around the pass width (tails).
const ROW_COUNTS: [usize; 8] = [1, 2, 7, PASS_ROWS, PASS_ROWS + 1, 15, 17, 33];

/// Edge scales (f16 bits) some blocks get: zero, the smallest subnormal, `−1`, the
/// largest finite, and a small normal.
const EDGE_SCALES: [u16; 5] = [0x0000, 0x0001, 0xBC00, 0x7BFF, 0x2E66];

/// `n` blocks of `fmt` from the synthetic generator, every 7th with an edge scale, and
/// each code byte from `code(byte index in the codes, rng)`.
fn blocks(fmt: &Format, n: usize, rng: &mut Rng, mut code: impl FnMut(usize, &mut Rng) -> u8) -> Vec<u8> {
    let mut r = synthetic_blocks(fmt.type_id, n, rng.next() as u32).unwrap();
    for (j, blk) in r.chunks_exact_mut(fmt.block_bytes).enumerate() {
        if j % 7 == 3 {
            blk[..2].copy_from_slice(&EDGE_SCALES[j % EDGE_SCALES.len()].to_le_bytes());
        }
        for (i, q) in blk[fmt.codes..].iter_mut().enumerate() {
            *q = code(i, rng);
        }
    }
    r
}

fn rows(n_rows: usize, nb: usize, bits: Bits, rng: &mut Rng) -> Vec<u8> {
    blocks(&Q1_0, n_rows * nb, rng, |i, rng| match bits {
        Bits::Random => rng.byte(),
        Bits::AllOnes => 0xFF,
        Bits::AllZeros => 0x00,
        Bits::Alternating => [0xAA, 0x55][i % 2],
    })
}

fn q8_rows(n_rows: usize, nb: usize, codes: Codes, rng: &mut Rng) -> Vec<u8> {
    blocks(&Q8_0, n_rows * nb, rng, |i, rng| match codes {
        Codes::Random => rng.byte(),
        Codes::Max => 127,
        Codes::Min => 0x80,
        Codes::Zero => 0,
        Codes::Extremes => [127, 0x80][i % 2],
    })
}

/// `n` activation blocks (one zero-scale block among them when `n > 2`).
fn acts(n: usize, mode: Acts, rng: &mut Rng) -> Vec<BlockQ8_0> {
    (0..n)
        .map(|i| {
            let d = if i == 2 { 0.0 } else { (1 + rng.next() % 4000) as f32 * 3.1e-5 };
            let qs = core::array::from_fn(|k| match mode {
                Acts::Random => rng.byte() as i8,
                Acts::Quantized => ((rng.next() % 255) as i16 - 127) as i8,
                Acts::Max => 127,
                Acts::Min => -128,
                Acts::Extremes => [127, -128][(i + k) % 2],
            });
            BlockQ8_0 { d, qs }
        })
        .collect()
}

/// Weight `i` of a `Q1_0` block: `+1` where the bit is set, `−1` where clear
/// (`bfi_gguf::vec_dot_q1_0`'s meaning).
fn q1_code(blk: &[u8], i: usize) -> i32 {
    if (blk[2 + i / 8] >> (i % 8)) & 1 != 0 {
        1
    } else {
        -1
    }
}

/// Weight `i` of a `Q8_0` block: its signed byte code.
fn q8_code(blk: &[u8], i: usize) -> i32 {
    i32::from(blk[2 + i] as i8)
}

/// The portable reference every ISA's pass of `fmt` must equal bit for bit: per row,
/// per sub-block in order, `acc = fma(d_w · d_y, Σ w·y, acc)`, `w` from `code`.
fn reference_of(fmt: &Format, code: fn(&[u8], usize) -> i32, rows: &[u8], xs: &[BlockQ8_0], out: &mut [f32]) {
    let rb = rows.len() / out.len();
    for (o, row) in out.iter_mut().zip(rows.chunks_exact(rb)) {
        let mut acc = 0.0f32;
        for (b, blk) in row.chunks_exact(fmt.block_bytes).enumerate() {
            let dw = bfi_gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for s in 0..fmt.subs {
                let y = &xs[fmt.subs * b + s];
                let v: i32 = (0..QK8_0).map(|k| code(blk, QK8_0 * s + k) * i32::from(y.qs[k])).sum();
                acc = (dw * y.d).mul_add(v as f32, acc);
            }
        }
        *o = acc;
    }
}

/// The `Q1_0` reference.
fn reference(rows: &[u8], xs: &[BlockQ8_0], out: &mut [f32]) {
    reference_of(&Q1_0, q1_code, rows, xs, out)
}

/// `k`'s decode kernel of a `Q8_0`-activation type, called as `(rows, xs, ysum, out)`.
fn decode_entry(k: &Kernels, type_id: u32) -> impl Fn(&[u8], &[BlockQ8_0], &[i32], &mut [f32]) {
    let rows: RowsFn = k
        .decode_rows
        .iter()
        .find(|d| d.format.type_id == type_id)
        .map(|d| d.rows)
        .unwrap_or_else(|| panic!("{}: no decode kernel for type {type_id}", k.level.name()));
    move |w, xs, ysum, out| rows(w, &DecodeActs { q8_0: xs, q8_0_sums: ysum, q8k: &[] }, out)
}

fn tile_of(k: &Kernels, fmt: &Format) -> TileFn<BlockQ8_0> {
    match k.tiles.iter().find(|q| q.type_id == fmt.type_id).map(|q| q.tile) {
        Some(QuantTile::Q8_0(tile, _)) => tile,
        _ => panic!("{}: {} has no Q8_0 tile", k.level.name(), fmt.name),
    }
}

fn bits_of(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One case: `k`'s decode kernel of `fmt` on the rows `w` (`nb` blocks each) equals the
/// reference (when `vs_reference`) and `k`'s own 1-row tile at width 1, the prefill path
/// (when `vs_tile`), bit for bit.
#[allow(clippy::too_many_arguments)]
fn check(k: &Kernels, fmt: &Format, code: fn(&[u8], usize) -> i32, w: &[u8], nb: usize, xs: &[BlockQ8_0], vs: (bool, bool), case: &str) {
    let n_rows = w.len() / (nb * fmt.block_bytes);
    let mut ysum = vec![0i32; xs.len()];
    act_sums(xs, &mut ysum);
    let mut got = vec![f32::NAN; n_rows];
    decode_entry(k, fmt.type_id)(w, xs, &ysum, &mut got);
    if vs.0 {
        let mut want = vec![0.0f32; n_rows];
        reference_of(fmt, code, w, &xs[..nb * fmt.subs], &mut want);
        assert_eq!(bits_of(&got), bits_of(&want), "{case}: decode rows vs reference");
    }
    if vs.1 {
        let tile = tile_of(k, fmt);
        let tiled: Vec<f32> = w
            .chunks_exact(nb * fmt.block_bytes)
            .map(|row| {
                let mut y = [0.0f32];
                tile(row, xs, xs.len(), &mut y);
                y[0]
            })
            .collect();
        assert_eq!(bits_of(&got), bits_of(&tiled), "{case}: decode rows vs tile");
    }
}

/// `k`'s `Q1_0` decode kernel equals [`reference`] bit for bit on random and edge
/// blocks (all-ones / all-zeros bits, `±127` / `−128` activations, edge scales) over
/// row counts around the pass width (tails), and equals `k`'s own 1-row tile at width 1
/// (the prefill path) wherever the activations are in the quantizer's range.
pub(super) fn assert_decode_rows_match_reference(k: &Kernels) {
    let name = k.level.name();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for bits in [Bits::Random, Bits::AllOnes, Bits::AllZeros, Bits::Alternating] {
        for mode in ACTS {
            for nb in [1, 3, 16] {
                for n_rows in ROW_COUNTS {
                    let w = rows(n_rows, nb, bits, &mut rng);
                    // One block of padding past the row's own: the kernel reads only its own.
                    let xs = acts(nb * SUBS + 1, mode, &mut rng);
                    let case = format!("{name}: {bits:?} bits, {mode:?} acts, {nb} blocks, {n_rows} rows");
                    check(k, &Q1_0, q1_code, &w, nb, &xs, (true, mode.quantizer_range()), &case);
                }
            }
        }
    }
}

/// `k`'s `Q8_0` decode kernel equals `k`'s own 1-row tile at width 1 (the prefill path)
/// bit for bit on random and edge blocks (`±127` / `−128` codes and activations, zero /
/// subnormal / max f16 scales) over row counts around the pass width, and equals the
/// scalar reference wherever the activations are in the quantizer's range (the AVX2
/// tile's `|w| · sign(y, w)` byte dot, which the pass shares, wraps `−(−128)`).
pub(super) fn assert_q8_0_decode_rows_match_reference(k: &Kernels) {
    let name = k.level.name();
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    for codes in [Codes::Random, Codes::Max, Codes::Min, Codes::Zero, Codes::Extremes] {
        for mode in ACTS {
            for nb in [1, 5, 40] {
                for n_rows in ROW_COUNTS {
                    let w = q8_rows(n_rows, nb, codes, &mut rng);
                    let xs = acts(nb + 1, mode, &mut rng);
                    let case = format!("{name}: {codes:?} codes, {mode:?} acts, {nb} blocks, {n_rows} rows");
                    check(k, &Q8_0, q8_code, &w, nb, &xs, (mode.quantizer_range(), true), &case);
                }
            }
        }
    }
}

#[test]
fn every_format_is_its_ggml_block() {
    for (fmt, id) in [(&Q1_0, TYPE_Q1_0), (&Q8_0, TYPE_Q8_0)] {
        let ty = bfi_gguf::lookup_type(id).unwrap();
        assert_eq!(fmt.type_id, id, "{}", fmt.name);
        assert_eq!(fmt.block_bytes, ty.block_bytes, "{}", fmt.name);
        assert_eq!(fmt.subs * QK8_0, ty.block_elems, "{}", fmt.name);
        assert_eq!(fmt.codes + fmt.subs * fmt.sub_bytes, fmt.block_bytes, "{}: codes fill the block", fmt.name);
    }
    assert!(Q1_0.sums && !Q8_0.sums, "only Q1_0 reads the activation sums");
}

#[test]
fn the_scale_packing_holds_each_rows_f16_bits_in_row_order() {
    // Eight rows of three Q8_0 blocks; block 1's scale of row r gets distinct edge bits
    // (one odd byte offset into a row buffer, so the reads are unaligned).
    let bits: [u16; PASS_ROWS] = [0x0000, 0x0001, 0xBC00, 0x7BFF, 0x2E66, 0x8000, 0x3C00, 0xFBFF];
    let rb = 3 * Q8_0.block_bytes;
    let mut buf = vec![0xA5u8; 1 + PASS_ROWS * rb];
    let off = Q8_0.block_bytes;
    for (r, &h) in bits.iter().enumerate() {
        buf[1 + r * rb + off..][..2].copy_from_slice(&h.to_le_bytes());
    }
    let ptr: [*const u8; PASS_ROWS] = core::array::from_fn(|r| buf[1 + r * rb..].as_ptr());
    // SAFETY: every row holds its 2 scale bytes at `off`.
    let (lo, hi) = unsafe { pack_scales(&ptr, off) };
    for (r, &h) in bits.iter().enumerate() {
        let word = if r < 4 { lo } else { hi };
        let got = (word >> (16 * (r % 4))) as u16;
        let scalar = u16::from_le_bytes([buf[1 + r * rb + off], buf[2 + r * rb + off]]);
        assert_eq!((got, scalar), (h, h), "row {r}");
        assert_eq!(bfi_gguf::f16_to_f32(got).to_bits(), bfi_gguf::f16_to_f32(scalar).to_bits(), "row {r}");
    }
}

#[test]
fn the_driver_runs_full_passes_and_keeps_only_the_real_rows() {
    // A fake pass that answers each slot with its row's first scale byte: a short last
    // pass repeats its last row in the spare slots, and only the real rows are written.
    let nb = 2;
    let rb = nb * Q1_0_BLOCK_BYTES;
    for n in [1, 5, PASS_ROWS, PASS_ROWS + 3, 3 * PASS_ROWS - 1] {
        let mut w = vec![0u8; n * rb];
        for (i, row) in w.chunks_exact_mut(rb).enumerate() {
            row[0] = i as u8 + 1;
        }
        // One spare block and sum past the rows' own: the pass sees only the rows' own.
        let xs = vec![BlockQ8_0::ZERO; nb * SUBS + 1];
        let ysum = vec![0i32; nb * SUBS + 1];
        let mut out = vec![-1.0f32; n];
        drive(&Q1_0, &w, &xs, &ysum, &mut out, &|r, ysum, x| {
            assert_eq!((ysum.len(), x.len()), (nb * SUBS, nb * SUBS));
            assert!(r.iter().all(|row| row.len() == rb));
            core::array::from_fn(|i| f32::from(r[i][0]))
        });
        let want: Vec<f32> = (1..=n).map(|i| i as f32).collect();
        assert_eq!(out, want, "{n} rows");
    }
}

#[test]
fn the_activation_sums_reach_the_pass_unchanged() {
    let xs: Vec<BlockQ8_0> = (0..SUBS)
        .map(|i| BlockQ8_0 { d: 1.0, qs: core::array::from_fn(|k| [127, -128, i as i8, -(k as i8)][k % 4]) })
        .collect();
    let want: Vec<i32> = xs.iter().map(|b| b.qs.iter().map(|&q| i32::from(q)).sum()).collect();
    let mut ysum = vec![0i32; SUBS];
    act_sums(&xs, &mut ysum);
    assert_eq!(ysum, want, "act_sums is Σ qs per block");
    let w = vec![0u8; Q1_0_BLOCK_BYTES];
    let mut out = [0.0f32];
    drive(&Q1_0, &w, &xs, &ysum, &mut out, &|_, ysum, _| {
        assert_eq!(ysum, &want[..]);
        [0.0; PASS_ROWS]
    });
}

#[test]
fn a_format_without_sums_needs_none_and_its_pass_sees_none() {
    // `Q8_0` reads no `Σy`: an empty sums buffer is accepted and the pass gets none.
    let nb = 3;
    let w = vec![0u8; 2 * nb * Q8_0.block_bytes];
    let xs = vec![BlockQ8_0::ZERO; nb];
    let mut out = [-1.0f32; 2];
    drive(&Q8_0, &w, &xs, &[], &mut out, &|r, ysum, x| {
        assert_eq!((ysum.len(), x.len()), (0, nb));
        assert!(r.iter().all(|row| row.len() == nb * Q8_0.block_bytes));
        [7.0; PASS_ROWS]
    });
    assert_eq!(out, [7.0; 2]);
}

#[test]
#[should_panic(expected = "q1_0 rows shape")]
fn a_short_decode_activation_buffer_is_refused() {
    let w = vec![0u8; Q1_0_BLOCK_BYTES];
    let xs = vec![BlockQ8_0::ZERO; SUBS - 1];
    drive(&Q1_0, &w, &xs, &[0; SUBS], &mut [0.0f32; 1], &|_, _, _| [0.0; PASS_ROWS]);
}

#[test]
#[should_panic(expected = "q1_0 rows shape")]
fn a_short_activation_sums_buffer_is_refused() {
    let w = vec![0u8; Q1_0_BLOCK_BYTES];
    let xs = vec![BlockQ8_0::ZERO; SUBS];
    drive(&Q1_0, &w, &xs, &[0; SUBS - 1], &mut [0.0f32; 1], &|_, _, _| [0.0; PASS_ROWS]);
}

#[test]
#[should_panic(expected = "q8_0 rows shape")]
fn a_short_q8_0_activation_buffer_is_refused() {
    let w = vec![0u8; 2 * Q8_0.block_bytes];
    drive(&Q8_0, &w, &[BlockQ8_0::ZERO], &[], &mut [0.0f32; 1], &|_, _, _| [0.0; PASS_ROWS]);
}

#[test]
fn the_reference_is_the_signed_sum_of_the_bits() {
    // All bits set: w = +1, the dot is Σ y; all clear: −Σ y. One block, d_w = 1.
    let mut w = vec![0u8; Q1_0_BLOCK_BYTES];
    w[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    let block = BlockQ8_0 { d: 1.0, qs: core::array::from_fn(|k| k as i8 - 16) };
    let xs = vec![block; SUBS];
    let sum: i32 = (0..32).map(|k| k - 16).sum::<i32>() * SUBS as i32;
    let mut out = [0.0f32];
    w[2..].fill(0xFF);
    reference(&w, &xs, &mut out);
    assert_eq!(out[0], sum as f32);
    w[2..].fill(0x00);
    reference(&w, &xs, &mut out);
    assert_eq!(out[0], -sum as f32);
}

#[test]
fn the_q8_0_reference_is_the_dot_of_the_codes() {
    // d_w = 1, d_y = 1: the dot is Σ code·y, edge codes and activations included.
    let mut w = vec![0u8; Q8_0.block_bytes];
    w[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    let codes: [i8; QK8_0] = core::array::from_fn(|k| [127, -128, -1, k as i8][k % 4]);
    for (b, &c) in w[2..].iter_mut().zip(&codes) {
        *b = c as u8;
    }
    let block = BlockQ8_0 { d: 1.0, qs: core::array::from_fn(|k| [-127, 127, 5, -(k as i8)][k % 4]) };
    let want: i32 = codes.iter().zip(&block.qs).map(|(&c, &y)| i32::from(c) * i32::from(y)).sum();
    let mut out = [0.0f32];
    reference_of(&Q8_0, q8_code, &w, &[block], &mut out);
    assert_eq!(out[0], want as f32);
}

/// The K-quant (`Q8_K`-activation) checks, sharing this module's generator.
#[path = "decode_rows_k_tests.rs"]
pub(super) mod k;
