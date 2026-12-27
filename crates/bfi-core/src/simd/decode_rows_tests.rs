//! The shared "decode rows vs scalar reference and vs the 1-row tile" checks (`Q1_0`,
//! `Q8_0`) the per-arch modules ([`super::x86`], [`super::neon`]) run on their tables;
//! the driver's own tests are in [`driver`].

use super::act::{BlockQ8_0, QK8_0};
use super::kernel_cases::{Acts, Rng, EDGE_SCALES};
use super::decode_rows::{act_sums, DecodeActs, DecodeRows, Format, PASS_ROWS, Q1_0, Q8_0};
use super::{Kernels, QuantTile, TileFn};
use bfi_gguf::synthetic_blocks;

/// `Q1_0` sub-blocks per block.
const SUBS: usize = Q1_0.subs;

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

/// Row counts around the pass width (tails).
const ROW_COUNTS: [usize; 8] = [1, 2, 7, PASS_ROWS, PASS_ROWS + 1, 15, 17, 33];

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
            let d = Acts::scale(i, rng);
            BlockQ8_0 { d, qs: core::array::from_fn(|k| mode.byte(i, k, rng)) }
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

/// `k`'s decode entry of a `Q8_0`-activation type.
fn decode_entry(k: &Kernels, type_id: u32) -> &DecodeRows {
    let entry = k.decode_rows.iter().find(|d| d.format.type_id == type_id);
    entry.unwrap_or_else(|| panic!("{}: no decode kernel for type {type_id}", k.level.name()))
}

fn tile_of(k: &Kernels, fmt: &Format) -> TileFn<BlockQ8_0> {
    match k.tiles.iter().find(|q| q.type_id == fmt.type_id).map(|q| q.tile) {
        Some(QuantTile::Q8_0(tile, _)) => tile,
        _ => panic!("{}: {} has no Q8_0 tile", k.level.name(), fmt.name),
    }
}

pub(super) fn bits_of(v: &[f32]) -> Vec<u32> {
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
    let (entry, acts) = (decode_entry(k, fmt.type_id), DecodeActs { q8k: &[], q8_0: xs, q8_0_sums: &ysum });
    (entry.rows)(w, &acts, &mut got);
    let mut hinted = vec![f32::NAN; n_rows];
    (entry.rows_ahead)(w, &acts, w.as_ptr_range().end, &mut hinted);
    assert_eq!(bits_of(&hinted), bits_of(&got), "{case}: prefetch hints change no bit");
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
        for mode in Acts::ALL {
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

/// Every position in a 128-weight block gets a distinct activation. Toggle one bit
/// per row, then run one extra row through the tail. A swapped byte changes the dot.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_q1_0_decode_rows_pair_every_bit_with_its_activation() {
    use super::x86::{available, KERNELS};
    if !available() {
        crate::skip_test("AVX2+FMA+F16C not detected");
        return;
    }
    let width = SUBS * QK8_0;
    for fill in [0u8, 0xff] {
        let mut w = vec![fill; (width + 1) * Q1_0.block_bytes];
        for (bit, row) in w.chunks_exact_mut(Q1_0.block_bytes).enumerate() {
            row[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // f16 scale 1
            if bit < width {
                row[Q1_0.codes + bit / 8] ^= 1 << (bit % 8);
            }
        }
        // The scalar reference covers -128 too. The sign-based tile expects ±127.
        for start in [0i32, -128] {
            let xs: [BlockQ8_0; SUBS] = core::array::from_fn(|s| BlockQ8_0 {
                d: 1.0,
                qs: core::array::from_fn(|i| (start + (s * QK8_0 + i) as i32) as i8),
            });
            let case = format!("AVX2 Q1_0, fill {fill}, first activation {start}");
            check(&KERNELS, &Q1_0, q1_code, &w, 1, &xs, (true, start == 0), &case);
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
        for mode in Acts::ALL {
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

/// The driver's own tests and the references' sanity checks.
#[path = "decode_rows_driver_tests.rs"]
mod driver;
