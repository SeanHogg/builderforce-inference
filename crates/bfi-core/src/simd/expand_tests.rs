//! A stored group (`super::layout`) packed for the wide kernels by `WideGroup::expand`
//! against the repack of the GGUF rows it holds.

use super::layout::{kernel_of, Layout, LAYOUT_ROWS};
use super::prefill::{halves, wide_tables};
use super::prefill_tests::assert_refused;
use super::wide::{ExpandFn, WideGroup};
use crate::skip_test;
use bfi_gguf::synthetic_blocks;

/// The wide kernels of this CPU a stored group feeds, of every table it can run, with the layout and the `expand`.
fn expands() -> Vec<(&'static WideGroup, &'static Layout, ExpandFn)> {
    wide_tables().into_iter().flatten().filter_map(|g| Some((g, kernel_of(g.type_id)?.layout, g.expand.as_ref()?.expand))).collect()
}

/// [`expands`]; without one the test counts as skipped.
fn expands_or_skip() -> Vec<(&'static WideGroup, &'static Layout, ExpandFn)> {
    let all = expands();
    if all.is_empty() {
        skip_test("no stored group feeds a wide kernel at this level");
    }
    all
}

/// `bytes` (16 rows) as a stored group, and packed by the level's repack over a fill of
/// 0xAA, which stays wherever the repack writes nothing.
fn stored_and_packed(g: &WideGroup, l: &Layout, bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let row = bytes.len() / LAYOUT_ROWS;
    let rows: [&[u8]; LAYOUT_ROWS] = core::array::from_fn(|r| &bytes[r * row..(r + 1) * row]);
    let (mut stored, mut packed) = (vec![0; bytes.len()], vec![0xAA; row / l.block_bytes * l.block_elems / act_elems(g) * g.group_bytes]);
    l.write_group(l.write, &rows, &mut stored);
    (g.repack)(&rows, &mut packed);
    (stored, packed)
}

/// Weights per activation block of the type's kernel.
fn act_elems(g: &WideGroup) -> usize {
    match super::quant_dot(g.type_id).expect("a wide type is a tiled type").tile {
        super::QuantTile::Q8K(..) => super::act::QK_K,
        super::QuantTile::Q8_0(..) => super::act::QK8_0,
    }
}

#[test]
fn a_stored_group_expands_to_the_repack_of_its_rows_byte_for_byte() {
    for (g, l, expand) in expands_or_skip() {
        for blocks in [1, 2, 5] {
            let mut bytes = synthetic_blocks(l.type_id, LAYOUT_ROWS * blocks, 31 + blocks as u32).unwrap();
            for case in ["synthetic", "every bit pattern", "zero rows"] {
                match case {
                    // Scales that are not finite too: only the bytes count here.
                    "every bit pattern" => bytes.iter_mut().enumerate().for_each(|(i, b)| *b = (i * 167 + i / 251 * 13 + 5) as u8),
                    "zero rows" => bytes[3 * blocks * l.block_bytes..].fill(0),
                    _ => {}
                }
                let (stored, want) = stored_and_packed(g, l, &bytes);
                let mut got = vec![0xAA; want.len()];
                expand(&stored, &mut got);
                let at = got.iter().zip(&want).position(|(a, b)| a != b);
                assert_eq!(at, None, "type {} blocks {blocks} {case}: first other byte", l.type_id);
            }
        }
    }
}

#[test]
fn an_expand_into_the_wrong_size_is_refused() {
    for (g, l, expand) in expands_or_skip() {
        let (stored, packed) = stored_and_packed(g, l, &synthetic_blocks(l.type_id, 2 * LAYOUT_ROWS, 3).unwrap());
        let mut out = vec![0; packed.len()];
        assert_refused(|| expand(&stored, &mut out[1..]), "expand: a group");
        assert_refused(|| expand(&stored[1..], &mut out), "expand: a group");
    }
}

#[test]
fn a_stored_group_expands_to_the_repack_of_its_two_halves_byte_for_byte() {
    let mut compared = false;
    for ty in [bfi_gguf::TYPE_Q4_K, bfi_gguf::TYPE_Q6_K, bfi_gguf::TYPE_Q8_0] {
        let (Some(h), Some(k)) = (halves(ty), kernel_of(ty)) else { continue };
        compared = true;
        let super::QuantTile::Q8K(_, g) = super::quant_dot(ty).unwrap().tile else { panic!("type {ty}: a K-quant") };
        let l = k.layout;
        for blocks in [1, 2, 5] {
            for noise in [false, true] {
                let mut bytes = synthetic_blocks(ty, LAYOUT_ROWS * blocks, 41 + blocks as u32).unwrap();
                if noise {
                    bytes.iter_mut().enumerate().for_each(|(i, b)| *b = (i * 167 + i / 251 * 13 + 5) as u8);
                    // Finite scales: F16C quiets a NaN, the scalar repack keeps its bits.
                    let scales: &[usize] = if ty == bfi_gguf::TYPE_Q6_K { &[209] } else { &[1, 3] };
                    bytes.chunks_exact_mut(l.block_bytes).for_each(|b| scales.iter().for_each(|&at| b[at] &= 0x3b));
                }
                let rows: [&[u8]; LAYOUT_ROWS] = core::array::from_fn(|r| &bytes[r * blocks * l.block_bytes..][..blocks * l.block_bytes]);
                let half = blocks * g.group_bytes;
                let (mut stored, mut want, mut got) = (vec![0; bytes.len()], vec![0xAA; 2 * half], vec![0xAA; 2 * half]);
                l.write_group(l.write, &rows, &mut stored);
                rows.chunks_exact(8).zip(want.chunks_exact_mut(half)).for_each(|(r, o)| (g.repack)(r, o));
                (h.expand)(&stored, &mut got);
                assert_eq!(got.iter().zip(&want).position(|(a, b)| a != b), None, "type {ty} blocks {blocks} noise {noise}: first other byte");
                assert_refused(|| (h.expand)(&stored, &mut got[1..]), "expand: a group");
            }
        }
    }
    if !compared {
        skip_test("no stored group packs into halves at this level");
    }
}

/// `cargo test --release -p bfi-core time_prefill_gmacs -- --ignored --nocapture`.
#[test]
#[ignore]
fn time_prefill_gmacs_repack_and_expand() {
    println!("| type | 1024x1024 repacked from GGUF rows, ms | expanded from stored groups, ms |\n|---|---|---|");
    for (g, l, expand) in expands() {
        let bytes = synthetic_blocks(l.type_id, 1024 * 1024 / l.block_elems, 5).unwrap();
        let row = bytes.len() / 1024;
        let groups: Vec<_> = bytes.chunks_exact(LAYOUT_ROWS * row).map(|b| (b.chunks_exact(row).collect::<Vec<_>>(), stored_and_packed(g, l, b))).collect();
        // One task's rows at a time, as the matmul packs them.
        let len = groups[0].1 .1.len();
        let mut out = vec![0; 4 * len];
        let mut time = |pack: &dyn Fn(usize, &mut [u8])| {
            1e3 * super::gmacs_tests::seconds(20, || (0..groups.len()).for_each(|i| pack(i, std::hint::black_box(&mut out[i % 4 * len..][..len]))))
        };
        let (repack, expand) = (time(&|i, out| (g.repack)(&groups[i].0, out)), time(&|i, out| expand(&groups[i].1 .0, out)));
        println!("| {} | {repack:.3} | {expand:.3} |", bfi_gguf::lookup_type(l.type_id).unwrap().name);
    }
}
