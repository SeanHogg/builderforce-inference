//! Every [`super::prefill`] table this CPU runs, not only the one it picks, against what each
//! entry stands for: the level's own per-row kernels, the scalar quantizer, and the 1-row
//! tiles, bit for bit. A level without an entry has nothing to check.

use super::act::{quantize_into, quantize_rows, ActBlock, BlockQ8K, BlockQ8_0, QK8_0, QK_K};
use super::prefill::{runnable, AttnRows, Prefill, ADD_ROWS};
use super::tests::skip_note;
use super::wide::{panel, PanelBlock, WideGroup, WIDE_ROWS, WIDE_TOKENS};
use super::{axpy, dot_f32, quant_dot, QuantTile, TileFn};
use bfi_gguf::{lookup_type, synthetic_blocks, synthetic_floats as floats};

/// `call` panics with a message that holds `why`.
pub(super) fn assert_refused(call: impl FnOnce(), why: &str) {
    let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).expect_err("the call must be refused");
    let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
    assert!(msg.as_deref().is_some_and(|m| m.contains(why)), "refused with {msg:?}, not {why:?}");
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `check` on `entry` of every table this CPU runs.
fn each<E>(entry: impl Fn(&'static Prefill) -> Option<E>, check: impl Fn(E)) {
    let mut checked = 0;
    for e in runnable().filter_map(entry) {
        check(e);
        checked += 1;
    }
    if checked == 0 {
        skip_note("no such kernel at this level");
    }
}

#[test]
fn dots_equal_the_levels_dot_per_row() {
    each(|p| p.attn, check_dots);
}

fn check_dots(a: AttnRows) {
    for d in [1, 16, 32, 40, 64, 96, 128, 200] {
        for n in 1..=19 {
            let (k, q) = (floats(d, 5), floats(n * d, 6 + n as u32));
            let mut got = vec![f32::NAN; n];
            (a.dots)(&k, &q, &mut got);
            let want: Vec<f32> = q.chunks_exact(d).map(|q| dot_f32(&k, q)).collect();
            assert_eq!(bits(&got), bits(&want), "d={d} n={n}");
        }
    }
}

#[test]
fn add_rows_equal_the_levels_axpy_per_key_with_zero_weights_skipped() {
    each(|p| p.attn, check_add_rows);
}

fn check_add_rows(a: AttnRows) {
    for d in [1, 16, 40, 64, 100, 128, 144] {
        for rows in 1..=ADD_ROWS {
            for keys in [0, 1, 2, 9, 33] {
                for zeros in [false, true] {
                    let stride = 2 * d;
                    let mut v = floats((keys + rows) * stride + d, 7);
                    // Row r sees r keys more than row 0, as a unit's later tokens do.
                    let mut w: Vec<Vec<f32>> = (0..rows).map(|r| floats(keys + r, 8 + r as u32)).collect();
                    if zeros {
                        // A skipped key must stay skipped: its value row is not finite.
                        for w in w.iter_mut().filter(|w| w.len() > 1) {
                            w[1] = 0.0;
                        }
                        v[stride..stride + d].fill(f32::INFINITY);
                    }
                    let start = floats(rows * d, 20);
                    let (mut got, mut want) = (start.clone(), start);
                    let ws: Vec<&[f32]> = w.iter().map(Vec::as_slice).collect();
                    (a.add_rows)(&mut got.chunks_mut(d).collect::<Vec<_>>(), &ws, &v, stride);
                    for (o, w) in want.chunks_mut(d).zip(&w) {
                        for (s, &w) in w.iter().enumerate().filter(|(_, w)| **w != 0.0) {
                            axpy(o, w, &v[s * stride..s * stride + d]);
                        }
                    }
                    assert_eq!(bits(&got), bits(&want), "d={d} rows={rows} keys={keys} zeros={zeros}");
                }
            }
        }
    }
}

#[test]
fn regression_the_quantizer_equals_the_scalar_one_on_every_block() {
    // regression: activations were quantized by the scalar loop at every level.
    each(|p| p.quantize, check_quantizer);
}

fn check_quantizer(f: fn(&[f32], &mut [i8]) -> f32) {
    let check = |x: &[f32], what: &str| {
        let (mut got, mut want) = (vec![9i8; x.len()], vec![7i8; x.len()]);
        let (d, e) = (f(x, &mut got), quantize_into(x, &mut want));
        assert!(d.to_bits() == e.to_bits() || (d.is_nan() && e.is_nan()), "{what}: scale {d} vs {e}");
        assert_eq!(got, want, "{what}");
    };
    for n in [QK8_0, QK_K] {
        for seed in 0..200 {
            let scale = 2.0f32.powi(seed as i32 % 60 - 30);
            check(&floats(n, seed).iter().map(|v| v * scale).collect::<Vec<_>>(), "synthetic");
        }
        // Ties: 127 is the max, so the scale is 1 and every half rounds to even.
        let mut ties: Vec<f32> = (0..n).map(|i| (i % 253) as f32 * 0.5 - 63.0).collect();
        ties[3] = 127.0;
        check(&ties, "ties");
        check(&vec![0.0; n], "zeros");
        check(&vec![1e-42; n], "denormals");
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = floats(n, 4);
            x[n - 1] = bad;
            check(&x, "non-finite");
        }
    }
}

/// `n_tok` tokens of `n_in` activations: synthetic, or every value at the quantizer's
/// extremes (all +127, all −127, alternating).
fn acts<B: ActBlock>(n_tok: usize, n_in: usize, pattern: usize) -> Vec<B> {
    let x: Vec<f32> = match pattern {
        0 => floats(n_tok * n_in, 60 + n_tok as u32),
        1 => vec![1.5; n_tok * n_in],
        2 => vec![-1.5; n_tok * n_in],
        _ => (0..n_tok * n_in).map(|i| if i % 2 == 0 { 0.7 } else { -0.7 }).collect(),
    };
    quantize_rows::<B>(&x, n_tok, n_in)
}

fn check_wide<B: PanelBlock>(g: &WideGroup, tile: TileFn<B>) {
    let ty = lookup_type(g.type_id).unwrap();
    for nb in [1usize, 3] {
        let n_in = nb * ty.block_elems;
        let stride = n_in / B::ELEMS;
        let random = synthetic_blocks(g.type_id, WIDE_ROWS * nb, 70 + nb as u32).unwrap();
        // Every code bit set, the synthetic scales kept: the first bytes of a Q8_0 / Q1_0 /
        // PQ2_0 / Q4_K / Q5_K block hold its scale, a PTQ1_0 / Q6_K block's last ones do.
        let mut ones = random.clone();
        for blk in ones.chunks_exact_mut(ty.block_bytes) {
            let n = blk.len();
            let codes = if matches!(g.type_id, bfi_gguf::TYPE_PTQ1_0 | bfi_gguf::TYPE_Q6_K) { 0..n - 2 } else { 4..n };
            blk[codes].fill(if g.type_id == bfi_gguf::TYPE_Q8_0 { 0x80 } else { 0xFF });
            if g.type_id == bfi_gguf::TYPE_Q6_K {
                // Its 16 signed scales at their extreme, −128, over codes of 63.
                blk[192..208].fill(0x80);
            }
        }
        for (w, name) in [(&random, "synthetic"), (&ones, "saturated")] {
            let rows: Vec<&[u8]> = w.chunks_exact(nb * ty.block_bytes).collect();
            let mut packed = vec![0u8; stride * g.group_bytes];
            (g.repack)(&rows, &mut packed);
            for n_tok in 1..=WIDE_TOKENS {
                for pattern in 0..4 {
                    let xs = acts::<B>(n_tok, n_in, pattern);
                    let mut words = vec![0u32; xs.len() * B::WORDS];
                    panel(&xs, stride, &mut words);
                    let mut got = vec![[f32::NAN; WIDE_ROWS]; n_tok];
                    (g.dot)(&packed, &words, &mut got);
                    for (t, lanes) in got.iter().enumerate() {
                        for (r, row) in rows.iter().enumerate() {
                            let mut one = [0.0f32];
                            tile(row, &xs[t * stride..], stride, &mut one);
                            assert_eq!(lanes[r].to_bits(), one[0].to_bits(), "{} {name} blocks={nb} tokens={n_tok} acts={pattern} row {r} token {t}: {} vs tile {}", ty.name, lanes[r], one[0]);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn every_wide_group_equals_the_one_row_tile_bit_for_bit() {
    let groups: Vec<_> = runnable().flat_map(|p| p.wide).collect();
    if groups.is_empty() {
        return skip_note("no 16-row groups at this level");
    }
    for g in groups {
        match quant_dot(g.type_id).expect("a wide type is a tiled type").tile {
            QuantTile::Q8K(tile, _) => check_wide::<BlockQ8K>(g, tile),
            QuantTile::Q8_0(tile, _) => check_wide::<BlockQ8_0>(g, tile),
        }
    }
}

#[test]
fn a_short_panel_is_refused() {
    each(
        |p| p.wide.first(),
        |g| {
            let call = || (g.dot)(&vec![0u8; 2 * g.group_bytes], &[0u32; 7], &mut [[0.0; WIDE_ROWS]; 2]);
            assert_refused(call, "wide group shape");
        },
    );
}
