//! DeepSeek's attention without its compressed cache, in f32: every head's keys and values are
//! made in full from the compressed numbers of each token, and attended over as in any other
//! model. What `crate::mla` is compared with.

use super::mla_fixtures::{KV_RANK, N_KEY, N_PLAIN, N_ROT, N_VALUE, ORIGINAL_CTX, STRETCH};
use super::moe_fixtures::{MoeToy, N_HEAD};
use super::moe_reference::{add, dot, logits_by, mat, rms, scaled, softmax, Reference, ROPE_BASE};

/// How a toy is stretched: `Some` of the log multiplier for YaRN.
type Stretch = Option<f32>;

/// One token's query, key and value of each head.
struct Heads {
    q: Vec<Vec<f32>>,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

/// The logits after each of `tokens`, every head attending over keys and values of its own.
pub(super) fn uncompressed(toy: &MoeToy, tokens: &[u32], stretch: Stretch) -> Vec<Vec<f32>> {
    let pos: Vec<i32> = (0..).take(tokens.len()).collect();
    uncompressed_at(toy, (tokens, &pos), stretch)
}

/// [`uncompressed`] of tokens at the positions `pos`.
pub(super) fn uncompressed_at(toy: &MoeToy, (tokens, pos): (&[u32], &[i32]), stretch: Stretch) -> Vec<Vec<f32>> {
    logits_by(toy, tokens, |r, i, rows| {
        let seen: Vec<Heads> = rows.iter().zip(pos).map(|(x, &pos)| heads(r, i, pos, x, stretch)).collect();
        (0..rows.len()).map(|t| attention(r, i, &seen[..=t], stretch)).collect()
    })
}

fn heads(r: &Reference<'_>, i: usize, pos: i32, x: &[f32], stretch: Stretch) -> Heads {
    let h = rms(x, r.weight(i, "attn_norm.weight"));
    let q = match r.optional(i, "attn_q_a.weight") {
        Some(a) => mat(r.weight(i, "attn_q_b.weight"), &rms(&mat(a, &h), r.weight(i, "attn_q_a_norm.weight"))),
        None => mat(r.weight(i, "attn_q.weight"), &h),
    };
    let row = mat(r.weight(i, "attn_kv_a_mqa.weight"), &h);
    let c = rms(&row[..KV_RANK], r.weight(i, "attn_kv_a_norm.weight"));
    let k_pe = rotated(&row[KV_RANK..], pos, stretch);

    let (k_b, v_b) = (r.weight(i, "attn_k_b.weight"), r.weight(i, "attn_v_b.weight"));
    let with_rotated = |q: &[f32]| [&q[..N_PLAIN], rotated(&q[N_PLAIN..], pos, stretch).as_slice()].concat();
    // `attn_k_b` takes a query's plain part to the compressed numbers. The other way round it
    // makes a key from them.
    let key = |k_b: &[f32]| {
        let plain = (0..N_PLAIN).map(|p| (0..KV_RANK).map(|j| k_b[j * N_PLAIN + p] * c[j]).sum::<f32>());
        plain.chain(k_pe.iter().copied()).collect::<Vec<f32>>()
    };
    Heads {
        q: q.chunks(N_KEY).map(with_rotated).collect(),
        k: k_b.chunks(KV_RANK * N_PLAIN).map(key).collect(),
        v: v_b.chunks(N_VALUE * KV_RANK).map(|v_b| mat(v_b, &c)).collect(),
    }
}

/// Attention of the last token of `seen` over all of them.
fn attention(r: &Reference<'_>, i: usize, seen: &[Heads], stretch: Stretch) -> Vec<f32> {
    let magnitude = match stretch {
        None => 1.0,
        // Without a multiplier the scores have the square of the rotation's own magnitude.
        Some(multiplier) => 1.0 + 0.1 * STRETCH.ln() * if multiplier == 0.0 { 1.0 } else { multiplier },
    };
    let scale = magnitude * magnitude / (N_KEY as f32).sqrt();
    let last = &seen[seen.len() - 1];
    let head = |h: usize| {
        let weights = softmax(seen.iter().map(|token| dot(&last.q[h], &token.k[h]) * scale).collect());
        weights.iter().zip(seen).fold(vec![0.0; N_VALUE], |sum, (w, token)| add(&sum, &scaled(&token.v[h], *w)))
    };
    mat(r.weight(i, "attn_output.weight"), &(0..N_HEAD).flat_map(head).collect::<Vec<_>>())
}

/// `x` turned by the position, each value paired with the next.
fn rotated(x: &[f32], pos: i32, stretch: Stretch) -> Vec<f32> {
    let n = N_ROT as f32;
    // The pair that turns `turns` times within the original context.
    let pair_turning = |turns: f32| n * (ORIGINAL_CTX as f32 / (turns * 2.0 * std::f32::consts::PI)).ln() / (2.0 * ROPE_BASE.ln());
    let (fast, slow) = (pair_turning(32.0).floor(), pair_turning(1.0).ceil());
    let mut out = Vec::with_capacity(N_ROT);
    for (i, pair) in x.chunks(2).enumerate() {
        let trained = ROPE_BASE.powf(-2.0 * i as f32 / n);
        let (turn, magnitude) = match stretch {
            None => (trained, 1.0),
            Some(multiplier) => {
                let slowed = ((i as f32 - fast) / (slow - fast)).clamp(0.0, 1.0);
                let own = if multiplier == 0.0 { 1.0 + 0.1 * STRETCH.ln() } else { 1.0 };
                (trained * (slowed / STRETCH + 1.0 - slowed), own)
            }
        };
        let (sin, cos) = (pos as f32 * turn).sin_cos();
        out.extend([magnitude * (pair[0] * cos - pair[1] * sin), magnitude * (pair[0] * sin + pair[1] * cos)]);
    }
    out
}
