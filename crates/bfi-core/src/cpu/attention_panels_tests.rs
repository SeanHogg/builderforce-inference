//! Attention by panels against the same rows one token at a time.

use super::super::attention::{attend_window, attention_rows, Values, MAX_UNIT_TOKENS};
use super::super::gemv::Kernel;
use super::*;
use crate::backend::KeyWindow;
use crate::skip_test;
use bfi_gguf::synthetic_floats;

/// One query row alone over the keys it sees: the per-pair loop at any thread count.
fn alone(q: &[f32], k: &[f32], v: &[f32], d: usize) -> Vec<u32> {
    assert!(kernels(1, d).is_none(), "the reference is the per-pair loop");
    attention_rows(q, k, v, (1, 1, d), (k.len() / d, 1), true).iter().map(|x| x.to_bits()).collect()
}

#[test]
fn regression_a_prefill_by_panels_equals_one_token_at_a_time_bit_for_bit() {
    // regression: a prefill unit scattered every score into a row per query and softmaxed row
    // by row; it now keeps the scores key by key. Full panels, short ones, two to a unit,
    // more keys than a key block, cached keys before the prompt, a window over the last keys,
    // and scores spread far enough that some weights underflow to 0.
    const CACHED: usize = 21;
    for (tq, cached, hq, hkv, d, spread, window) in [
        (3 * MAX_UNIT_TOKENS + 5, 0, 4, 2, 128, 1.0, None),
        (KEY_BLOCK + 9, 0, 4, 2, 64, 6.0, None),
        (KEY_BLOCK + 40, CACHED, 3, 1, 96, 1.0, None),
        (4 * MAX_UNIT_TOKENS, 0, 2, 2, 32, 9.0, Some(20)),
        (KEY_BLOCK + 40, CACHED, 4, 2, 64, 1.0, Some(KEY_BLOCK + 3)),
        (33, 0, 3, 3, 100, 1.0, Some(7)),
    ] {
        let tk = tq + cached;
        let q: Vec<f32> = synthetic_floats(tq * hq * d, 41).iter().map(|x| x * spread).collect();
        let k: Vec<f32> = synthetic_floats(tk * hkv * d, 42).iter().map(|x| x * spread).collect();
        let v = synthetic_floats(tk * hkv * d, 43);
        let keys_seen = window.map(|keys| KeyWindow { keys, n_tokens: tq });
        let all = attend_window(&q, Kernel::F32(&k, d), Values::F32(&v), (tq, hq, d), (tk, hkv), true, keys_seen);
        let of_head = |x: &[f32], h: usize| x.chunks_exact(d).skip(h).step_by(hkv).flatten().copied().collect::<Vec<f32>>();
        let heads: Vec<_> = (0..hkv).map(|h| (of_head(&k, h), of_head(&v, h))).collect();
        for (i, (row, query)) in all.chunks_exact(d).zip(q.chunks_exact(d)).enumerate() {
            let (t, (k, v)) = (cached + i / hq, &heads[i % hq / (hq / hkv)]);
            let sees = window.map_or(0, |w: usize| (t + 1).saturating_sub(w)) * d..(t + 1) * d;
            let got: Vec<u32> = row.iter().map(|x| x.to_bits()).collect();
            assert_eq!(got, alone(query, &k[sees.clone()], &v[sees], d), "tq={tq} d={d} window={window:?}: token {t}, head {}", i % hq);
        }
    }
}

#[test]
fn a_unit_with_leftover_rows_keeps_every_rows_bits() {
    // A unit's last panel holds 1 to 16 rows; its other lanes are masked and never written out.
    let Some(p) = prefill::active().panels.as_ref() else { return skip_test("no attention panels at this level") };
    let (hkv, h, d, most) = (2, 1, 2 * p.step, 2 * PANEL_ROWS + 1);
    let n_keys = most + 40;
    let (q, k, v) = (synthetic_floats(most * d, 51), synthetic_floats(n_keys * hkv * d, 52), synthetic_floats(n_keys * hkv * d, 53));
    let of_head = |x: &[f32]| x.chunks_exact(d).skip(h).step_by(hkv).flatten().copied().collect::<Vec<f32>>();
    let (k1, v1) = (of_head(&k), of_head(&v));
    for n in 1..=most {
        // Row r sees keys r / 3 .. 40 + r: its own window and its own end.
        let rows: Vec<(usize, usize, usize)> = (0..n).map(|r| (r * d, 40 + r, r / 3)).collect();
        let mut out = vec![0.0f32; n * d];
        attend(p, &mut [Piece { unit: (h, 0, 0), t: 0, r0: 0, out: &mut out }], &q, &rows, (&k, &v), (h, hkv, d), 1.0 / (d as f32).sqrt());
        for (r, row) in out.chunks_exact(d).enumerate() {
            let sees = rows[r].2 * d..rows[r].1 * d;
            let got: Vec<u32> = row.iter().map(|x| x.to_bits()).collect();
            assert_eq!(got, alone(&q[r * d..(r + 1) * d], &k1[sees.clone()], &v1[sees], d), "row {r} of {n}");
        }
    }
}

#[test]
fn a_unit_comes_here_from_the_levels_min_rows_and_with_whole_heads() {
    let Some(p) = prefill::active().panels.as_ref() else { return assert!(kernels(PANEL_ROWS, 128).is_none()) };
    // One panel, then two: a short last panel costs a full one.
    for (n_rows, here) in [(0, false), (1, false), (p.min_rows - 1, false), (p.min_rows, true), (16, true), (17, false), (2 * p.min_rows - 1, false), (2 * p.min_rows, true), (32, true)] {
        assert_eq!(kernels(n_rows, 128).is_some(), here, "{n_rows} rows");
    }
    assert!(kernels(PANEL_ROWS, p.step + 1).is_none(), "a head with a tail stays on the per-pair kernels");
}

#[test]
fn regression_a_units_tokens_fill_whole_panels() {
    // regression: 129 tokens were cut into 8 units of 15 and one of 9, whose 18 rows ran on
    // the slower kernels.
    let here = kernels(PANEL_ROWS, 128).is_some();
    for (tokens, rows, want) in [(15, 2, 16), (13, 2, 16), (8, 2, 8), (16, 1, 16), (13, 1, 16), (3, 4, 4), (5, 3, 5), (1, 2, 1), (4, 2, 4), (16, 3, 16)] {
        let got = whole_panels(Plan { tokens, rows }, 128);
        assert_eq!(got, if here { want } else { tokens }, "{tokens} tokens of {rows} rows");
    }
}
