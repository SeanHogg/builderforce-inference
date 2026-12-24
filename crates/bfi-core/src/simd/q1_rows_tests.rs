//! Tests of the `Q1_0` decode-rows driver, plus the shared "decode rows vs scalar
//! reference and vs the 1-row tile" check the per-arch modules ([`super::x86`],
//! [`super::neon`]) run on their tables.

use super::act::{ActBlock, BlockQ8_0};
use super::q1_rows::{act_sums, drive, reference, RowsFn, PASS_ROWS, SUBS};
use super::{Kernels, QuantTile, Q1_0_BLOCK_BYTES};
use bfi_gguf::{synthetic_blocks, TYPE_Q1_0};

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
    /// Whether every byte is in the quantizer's `±127` (what the 1-row tile is exact on).
    fn quantizer_range(self) -> bool {
        matches!(self, Acts::Quantized | Acts::Max)
    }
}

/// Edge scales (f16 bits) some blocks get: zero, the smallest subnormal, `−1`, the
/// largest finite, and a small normal.
const EDGE_SCALES: [u16; 5] = [0x0000, 0x0001, 0xBC00, 0x7BFF, 0x2E66];

fn rows(n_rows: usize, nb: usize, bits: Bits, rng: &mut Rng) -> Vec<u8> {
    let mut r = synthetic_blocks(TYPE_Q1_0, n_rows * nb, rng.next() as u32).unwrap();
    for (j, blk) in r.chunks_exact_mut(Q1_0_BLOCK_BYTES).enumerate() {
        if j % 7 == 3 {
            blk[..2].copy_from_slice(&EDGE_SCALES[j % EDGE_SCALES.len()].to_le_bytes());
        }
        for (i, q) in blk[2..].iter_mut().enumerate() {
            *q = match bits {
                Bits::Random => rng.byte(),
                Bits::AllOnes => 0xFF,
                Bits::AllZeros => 0x00,
                Bits::Alternating => [0xAA, 0x55][i % 2],
            };
        }
    }
    r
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

fn decode_entry(k: &Kernels) -> RowsFn {
    k.decode_rows
        .iter()
        .find(|(id, _)| *id == TYPE_Q1_0)
        .map(|&(_, f)| f)
        .unwrap_or_else(|| panic!("{}: no Q1_0 decode kernel", k.level.name()))
}

fn bits_of(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `k`'s `Q1_0` decode kernel equals [`reference`] bit for bit on random and edge
/// blocks (all-ones / all-zeros bits, `±127` / `−128` activations, edge scales) over
/// row counts around the pass width (tails), and equals `k`'s own 1-row tile at width 1
/// (the prefill path) wherever the activations are in the quantizer's range.
pub(super) fn assert_decode_rows_match_reference(k: &Kernels) {
    let name = k.level.name();
    let decode = decode_entry(k);
    let tile = match k.tiles.iter().find(|q| q.type_id == TYPE_Q1_0).map(|q| q.tile) {
        Some(QuantTile::Q8_0(tile, _)) => tile,
        _ => panic!("{name}: Q1_0 has no Q8_0 tile"),
    };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for bits in [Bits::Random, Bits::AllOnes, Bits::AllZeros, Bits::Alternating] {
        for mode in [Acts::Random, Acts::Quantized, Acts::Max, Acts::Min, Acts::Extremes] {
            for nb in [1, 3, 16] {
                for n_rows in [1, 2, 7, PASS_ROWS, PASS_ROWS + 1, 15, 17, 33] {
                    let w = rows(n_rows, nb, bits, &mut rng);
                    // One block of padding past the row's own: the kernel reads only its own.
                    let xs = acts(nb * SUBS + 1, mode, &mut rng);
                    let mut ysum = vec![0i32; xs.len()];
                    act_sums(&xs, &mut ysum);
                    let mut got = vec![f32::NAN; n_rows];
                    decode(&w, &xs, &ysum, &mut got);
                    let mut want = vec![0.0f32; n_rows];
                    reference(&w, &xs[..nb * SUBS], &mut want);
                    let case = format!("{name}: {bits:?} bits, {mode:?} acts, {nb} blocks, {n_rows} rows");
                    assert_eq!(bits_of(&got), bits_of(&want), "{case}: decode rows vs reference");
                    if mode.quantizer_range() {
                        let rb = nb * Q1_0_BLOCK_BYTES;
                        let tiled: Vec<f32> = w
                            .chunks_exact(rb)
                            .map(|row| {
                                let mut y = [0.0f32];
                                tile(row, &xs, xs.len(), &mut y);
                                y[0]
                            })
                            .collect();
                        assert_eq!(bits_of(&got), bits_of(&tiled), "{case}: decode rows vs tile");
                    }
                }
            }
        }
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
        drive(&w, &xs, &ysum, &mut out, &|r, ysum, x| {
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
    drive(&w, &xs, &ysum, &mut out, &|_, ysum, _| {
        assert_eq!(ysum, &want[..]);
        [0.0; PASS_ROWS]
    });
}

#[test]
#[should_panic(expected = "q1_0 rows shape")]
fn a_short_decode_activation_buffer_is_refused() {
    let w = vec![0u8; Q1_0_BLOCK_BYTES];
    let xs = vec![BlockQ8_0::ZERO; SUBS - 1];
    drive(&w, &xs, &[0; SUBS], &mut [0.0f32; 1], &|_, _, _| [0.0; PASS_ROWS]);
}

#[test]
#[should_panic(expected = "q1_0 rows shape")]
fn a_short_activation_sums_buffer_is_refused() {
    let w = vec![0u8; Q1_0_BLOCK_BYTES];
    let xs = vec![BlockQ8_0::ZERO; SUBS];
    drive(&w, &xs, &[0; SUBS - 1], &mut [0.0f32; 1], &|_, _, _| [0.0; PASS_ROWS]);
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
