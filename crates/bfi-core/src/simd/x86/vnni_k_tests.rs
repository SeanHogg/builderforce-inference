//! The VNNI K-quant dots ([`super::Dp`]) against the AVX2 ones: every row sum totals
//! the AVX2 sum on extreme blocks and activations (the `packs` bound at `63 · −128 · 4`),
//! and every VNNI K pass equals the AVX2 K pass bit for bit. Each test returns early
//! (with a note) on a CPU without the variant's features.

use core::arch::x86_64::*;

use super::super::decode_rows_k::{Avx2K, KLoop, KRowSums, Maddubs, Q4K, Q5K, Q6K};
use super::super::vnni::{avx512_vnni, avx_vnni, Evex, Vex};
use super::Dp;
use crate::simd::act::{ActBlock, BlockQ8K};
use crate::simd::decode_rows::{drive, Format, On, Pass, Q4_K, Q5_K, Q6_K};
use crate::simd::tests::skip_note;
use bfi_gguf::synthetic_blocks;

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

/// Code / scale byte patterns: random, all `0xFF` (largest values, `Q4_K`/`Q5_K` scales
/// and mins 63, `Q6_K` scales −1), all `0x80` (`Q6_K` scales −128), all zero.
const CODES: [Option<u8>; 4] = [None, Some(0xFF), Some(0x80), Some(0x00)];

/// `n` blocks of `fmt`, every byte from `code` (random when `None`), then finite random
/// f16 scales (`d`, and `dmin` for a format with mins).
fn blocks(fmt: &Format, n: usize, code: Option<u8>, rng: &mut Rng) -> Vec<u8> {
    let mut w = synthetic_blocks(fmt.type_id, n, rng.next() as u32).expect("synthetic blocks");
    for blk in w.chunks_exact_mut(fmt.block_bytes) {
        for b in blk.iter_mut() {
            *b = code.unwrap_or_else(|| rng.byte());
        }
        for off in [Some(fmt.scale), fmt.min].into_iter().flatten() {
            let h = (rng.next() as u16 & 0x3FFF) | (((rng.next() >> 9) as u16 & 1) << 15);
            blk[off..off + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    w
}

/// `n` `Q8_K` activation blocks with consistent `bsums`: mode 0 any int8 (`−128`
/// included), 1 all `−128`, 2 all `127`, 3 `127` / `−128` alternating.
fn acts(n: usize, mode: usize, rng: &mut Rng) -> Vec<BlockQ8K> {
    (0..n)
        .map(|i| {
            let mut y = BlockQ8K::ZERO;
            y.d = (1 + rng.next() % 4000) as f32 * 3.1e-5;
            for (k, q) in y.qs.iter_mut().enumerate() {
                *q = match mode {
                    1 => -128,
                    2 => 127,
                    3 => [127, -128][(i + k) % 2],
                    _ => rng.byte() as i8,
                };
            }
            for (s, q) in y.bsums.iter_mut().zip(y.qs.chunks_exact(16)) {
                *s = q.iter().map(|&v| i16::from(v)).sum();
            }
            y
        })
        .collect()
}

/// `$name::<R>`: the totals of `R::sums`' `S` and `M` lanes, compiled with `$features`.
macro_rules! sums_with {
    ($name:ident, $features:literal) => {
        /// SAFETY (caller): the CPU has the features; `blk` is a whole block of `R::FORMAT`.
        #[target_feature(enable = $features)]
        unsafe fn $name<R: KRowSums>(blk: &[u8], y: &BlockQ8K) -> (i64, i64) {
            let (mut s, mut m) = ([0i32; 8], [0i32; 8]);
            // SAFETY: the caller guarantees the features and the block; `s`, `m` are 32 bytes.
            unsafe {
                let (vs, vm) = R::sums(blk.as_ptr(), y);
                _mm256_storeu_si256(s.as_mut_ptr().cast(), vs);
                _mm256_storeu_si256(m.as_mut_ptr().cast(), vm);
            }
            let total = |v: [i32; 8]| v.iter().map(|&x| i64::from(x)).sum::<i64>();
            (total(s), total(m))
        }
    };
}

sums_with!(sums_vex, "avx2,fma,f16c,avxvnni");
sums_with!(sums_evex, "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni");

type SumsFn<'a> = &'a dyn Fn(&[u8], &BlockQ8K) -> (i64, i64);

/// `vnni`'s row sums total `avx2`'s on every code and activation pattern.
fn assert_sums_equal(fmt: &Format, name: &str, vnni: SumsFn<'_>, avx2: SumsFn<'_>) {
    let mut rng = Rng(0x5DEE_CE66_D1CE_4E5B);
    for (c, &code) in CODES.iter().enumerate() {
        for mode in 0..4 {
            for _ in 0..6 {
                let w = blocks(fmt, 1, code, &mut rng);
                let y = &acts(1, mode, &mut rng)[0];
                assert_eq!(vnni(&w, y), avx2(&w, y), "{name}: codes #{c}, acts #{mode}");
            }
        }
    }
}

#[test]
fn the_vnni_k_row_sums_total_the_avx2_row_sums_on_extreme_blocks() {
    // SAFETY (each closure): called only after the variant's features were detected; the
    // blocks are whole blocks of the format.
    if avx_vnni() {
        assert_sums_equal(&Q4_K, "avxvnni q4_k", &|w, y| unsafe { sums_vex::<Q4K<Dp<Vex>>>(w, y) }, &|w, y| unsafe {
            sums_vex::<Q4K<Maddubs>>(w, y)
        });
        assert_sums_equal(&Q5_K, "avxvnni q5_k", &|w, y| unsafe { sums_vex::<Q5K<Dp<Vex>>>(w, y) }, &|w, y| unsafe {
            sums_vex::<Q5K<Maddubs>>(w, y)
        });
        assert_sums_equal(&Q6_K, "avxvnni q6_k", &|w, y| unsafe { sums_vex::<Q6K<Dp<Vex>>>(w, y) }, &|w, y| unsafe {
            sums_vex::<Q6K<Maddubs>>(w, y)
        });
    } else {
        skip_note("AVX-VNNI not detected; VNNI K sums test skipped");
    }
    if avx512_vnni() {
        assert_sums_equal(&Q4_K, "avx512vnni q4_k", &|w, y| unsafe { sums_evex::<Q4K<Dp<Evex>>>(w, y) }, &|w, y| unsafe {
            sums_evex::<Q4K<Maddubs>>(w, y)
        });
        assert_sums_equal(&Q5_K, "avx512vnni q5_k", &|w, y| unsafe { sums_evex::<Q5K<Dp<Evex>>>(w, y) }, &|w, y| unsafe {
            sums_evex::<Q5K<Maddubs>>(w, y)
        });
        assert_sums_equal(&Q6_K, "avx512vnni q6_k", &|w, y| unsafe { sums_evex::<Q6K<Dp<Evex>>>(w, y) }, &|w, y| unsafe {
            sums_evex::<Q6K<Maddubs>>(w, y)
        });
    } else {
        skip_note("AVX-512 VNNI/BW/VL not detected; VNNI K sums test skipped");
    }
}

/// `P`'s pass over all rows through the driver (8 at a time, the tail rule), as bits.
/// SAFETY (caller): the CPU has `P`'s features.
unsafe fn run<P: Pass<Act = BlockQ8K>>(rows: &[u8], n_rows: usize, xs: &[BlockQ8K]) -> Vec<u32> {
    let mut out = vec![f32::NAN; n_rows];
    // SAFETY: the caller guarantees the features; `drive` hands the pass its shape.
    drive(P::FORMAT, rows, xs, &[], &mut out, &|r, ys, x| unsafe { P::pass(r, ys, x) });
    out.iter().map(|v| v.to_bits()).collect()
}

/// `V`'s pass equals the AVX2 K pass `A` bit for bit on every code and activation
/// pattern, row counts around the pass and short / long rows.
fn assert_pass_equals_avx2<V, A>(fmt: &Format, name: &str)
where
    V: Pass<Act = BlockQ8K>,
    A: Pass<Act = BlockQ8K>,
{
    let mut rng = Rng(0x9E6C_63D0_676A_9A99);
    for (c, &code) in CODES.iter().enumerate() {
        for mode in 0..4 {
            for nb in [1, 3] {
                for n_rows in [1, 7, 8, 9, 17] {
                    let rows = blocks(fmt, n_rows * nb, code, &mut rng);
                    let xs = acts(nb, mode, &mut rng);
                    let case = format!("{name}: codes #{c}, acts #{mode}, {nb} blocks, {n_rows} rows");
                    // SAFETY: the caller detected `V`'s features (a superset of `A`'s).
                    let (v, a) = unsafe { (run::<V>(&rows, n_rows, &xs), run::<A>(&rows, n_rows, &xs)) };
                    assert_eq!(v, a, "{case}: VNNI K pass vs AVX2 K pass");
                }
            }
        }
    }
}

#[test]
fn regression_avx_vnni_k_quant_passes_equal_the_avx2_k_passes_bit_for_bit() {
    if !avx_vnni() {
        skip_note("AVX-VNNI not detected; VNNI K pass test skipped");
        return;
    }
    assert_pass_equals_avx2::<On<Vex, KLoop<Q4K<Dp<Vex>>>>, Avx2K<Q4K>>(&Q4_K, "avxvnni q4_k");
    assert_pass_equals_avx2::<On<Vex, KLoop<Q5K<Dp<Vex>>>>, Avx2K<Q5K>>(&Q5_K, "avxvnni q5_k");
    assert_pass_equals_avx2::<On<Vex, KLoop<Q6K<Dp<Vex>>>>, Avx2K<Q6K>>(&Q6_K, "avxvnni q6_k");
}

#[test]
fn regression_avx512_vnni_k_quant_passes_equal_the_avx2_k_passes_bit_for_bit() {
    if !avx512_vnni() {
        skip_note("AVX-512 VNNI/BW/VL not detected; VNNI K pass test skipped");
        return;
    }
    assert_pass_equals_avx2::<On<Evex, KLoop<Q4K<Dp<Evex>>>>, Avx2K<Q4K>>(&Q4_K, "avx512vnni q4_k");
    assert_pass_equals_avx2::<On<Evex, KLoop<Q5K<Dp<Evex>>>>, Avx2K<Q5K>>(&Q5_K, "avx512vnni q5_k");
    assert_pass_equals_avx2::<On<Evex, KLoop<Q6K<Dp<Evex>>>>, Avx2K<Q6K>>(&Q6_K, "avx512vnni q6_k");
}
