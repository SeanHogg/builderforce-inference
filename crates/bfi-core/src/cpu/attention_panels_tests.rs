//! Attention by panels against the same rows one token at a time.

use super::super::attention::{attend_window, attention_rows, Values, MAX_UNIT_TOKENS};
use super::super::gemv::Kernel;
use super::*;
use crate::backend::KeyWindow;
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
fn a_unit_comes_here_from_the_levels_min_rows_and_with_whole_heads() {
    let Some(p) = prefill::active().panels.as_ref() else { return assert!(kernels(PANEL_ROWS, 128).is_none()) };
    assert!(kernels(p.min_rows, 128).is_some() && kernels(p.min_rows - 1, 128).is_none());
    assert!(kernels(PANEL_ROWS, p.step + 1).is_none(), "a head with a tail stays on the per-pair kernels");
}
