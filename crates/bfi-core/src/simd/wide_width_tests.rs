//! The register-tile widths of a level's 16-row kernels against each other (the shared
//! suite, `simd::prefill_tests`, checks the tables' against the 1-row tiles), and their
//! speed at each.

use super::act::{quantize_rows, ActBlock, BlockQ8K, BlockQ8_0};
use super::gmacs_tests::gmacs;
use super::wide::{panel, PanelBlock, WideFn, WideGroup, WIDE_ROWS, WIDE_TOKENS};
use bfi_gguf::{lookup_type, synthetic_blocks, synthetic_floats, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K};

/// A table entry's kernel at 2, 4, 6 and 8 tokens per register tile.
pub(super) type Widths = fn(&WideGroup) -> [WideFn; 4];

/// 16 rows of `n_in` weights, repacked, and a panel of `tokens` tokens.
fn inputs(g: &WideGroup, n_in: usize, tokens: usize) -> (Vec<u8>, Vec<u32>) {
    fn words<B: PanelBlock>(n_in: usize, tokens: usize) -> Vec<u32> {
        let xs = quantize_rows::<B>(&synthetic_floats(tokens * n_in, 6), tokens, n_in);
        let mut out = vec![0u32; xs.len() * B::WORDS];
        panel(&xs, n_in / B::ELEMS, &mut out);
        out
    }
    let ty = lookup_type(g.type_id).unwrap();
    let w = synthetic_blocks(g.type_id, WIDE_ROWS * n_in / ty.block_elems, 5).unwrap();
    let rows: Vec<&[u8]> = w.chunks_exact(w.len() / WIDE_ROWS).collect();
    let k = matches!(g.type_id, TYPE_Q4_K | TYPE_Q5_K | TYPE_Q6_K);
    let stride = n_in / if k { BlockQ8K::ELEMS } else { BlockQ8_0::ELEMS };
    let mut packed = vec![0u8; stride * g.group_bytes];
    (g.repack)(&rows, &mut packed);
    (packed, if k { words::<BlockQ8K>(n_in, tokens) } else { words::<BlockQ8_0>(n_in, tokens) })
}

pub(super) fn assert_every_width_gives_the_same_bits(groups: &[WideGroup], widths: Widths) {
    for g in groups {
        for tokens in 1..=WIDE_TOKENS {
            let (packed, panel) = inputs(g, 512, tokens);
            let all = widths(g).map(|f| {
                let mut out = vec![[f32::NAN; WIDE_ROWS]; tokens];
                f(&packed, &panel, &mut out);
                out.concat().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            });
            assert!(all.iter().all(|v| *v == all[0]), "type {} tokens {tokens}", g.type_id);
        }
    }
}

/// Print each kernel's GMAC/s in L1, by width.
pub(super) fn time_widths(table: &str, groups: &[WideGroup], widths: Widths) {
    println!("| {table} | 2 tokens, L1 | 4 | 6 | 8 |\n|---|---|---|---|---|");
    for g in groups {
        let (packed, panel) = inputs(g, 256, WIDE_TOKENS);
        let speeds = widths(g).map(|f| {
            let mut out = [[0.0f32; WIDE_ROWS]; WIDE_TOKENS];
            let run = || f(std::hint::black_box(&packed), std::hint::black_box(&panel), std::hint::black_box(&mut out));
            gmacs(WIDE_ROWS * 256 * WIDE_TOKENS, 20_000, run)
        });
        println!("| {} | {:.0} | {:.0} | {:.0} | {:.0} |", lookup_type(g.type_id).unwrap().name, speeds[0], speeds[1], speeds[2], speeds[3]);
    }
}
