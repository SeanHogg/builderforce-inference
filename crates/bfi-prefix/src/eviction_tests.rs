//! Eviction reads the next victim off an ordered index: the same victims as the scan of
//! every entry it replaced, without the scan.

use bfi_core::Tensor;
use bfi_models::{Logits, SeqState};

use crate::lru::LOOKED;
use crate::PrefixCache;

const P: usize = 4;

/// `n` tokens of one layer, one float a row.
fn state(n: usize, recurrent: Vec<Option<Tensor>>) -> SeqState {
    let rows = |x: f32| vec![Tensor::f32(vec![n, 1, 1], vec![x; n])];
    SeqState::from_host(n, rows(1.0), rows(2.0), recurrent)
}

fn insert(c: &mut PrefixCache, tokens: &[u32]) {
    c.insert_owned(tokens.to_vec(), state(tokens.len(), vec![None]), Logits { values: vec![0.5] });
}

/// Bytes the cache holds for `tokens` alone.
fn bytes_of(tokens: &[u32], page_tokens: usize) -> usize {
    let mut c = PrefixCache::with_page_tokens(1 << 20, page_tokens);
    insert(&mut c, tokens);
    c.used_bytes()
}

#[test]
fn regression_an_eviction_looks_at_the_oldest_entry_not_at_all_of_them() {
    // regression: every eviction scanned every entry (or page) for the oldest, so a full
    // cache of P entries paid O(P) an insert.
    for page_tokens in [0, P] {
        for held in [16u32, 128, 1024] {
            let seq = |i: u32| [i, i + 1, i + 2, i + 3].map(|t| t + 10 * i);
            let mut c = PrefixCache::with_page_tokens(held as usize * bytes_of(&seq(0), page_tokens), page_tokens);
            for i in 0..held {
                insert(&mut c, &seq(i));
            }
            assert_eq!(c.len(), held as usize, "full");
            let before = LOOKED.with(|l| l.get());
            insert(&mut c, &seq(held));
            assert_eq!(LOOKED.with(|l| l.get()) - before, 1, "{held} held, pages of {page_tokens}");
            assert_eq!(c.len(), held as usize);
            let mut probe = seq(0).to_vec();
            probe.push(7);
            assert!(c.pages.lookup(&probe).is_none(), "the oldest went");
            assert!(c.snap.lookup(&probe).is_none_or(|hit| hit.matched < P), "the oldest went");
        }
    }
}

#[test]
fn regression_the_eviction_order_is_the_full_scans() {
    // The index is kept by every insert, restore, removal and eviction. After each step of
    // a random run over sequences that share prefixes, it names the entry the former scan
    // finds, the protected leaf excluded.
    let mut seed = 0x9e37_79b9_u64;
    let mut below = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for page_tokens in [0, P] {
        let mut c = PrefixCache::with_page_tokens(20 * bytes_of(&[1; P], page_tokens), page_tokens);
        let mut most = 0;
        for step in 0..3000 {
            // Two values a page: prefixes are shared, pages gain and lose children.
            let pages = 1 + below(5) as usize;
            let tokens: Vec<u32> = (0..pages).flat_map(|_| [below(2) as u32; P]).collect();
            match below(8) {
                0..=4 => insert(&mut c, &tokens),
                5 | 6 => {
                    if let Some(hit) = c.lookup(&tokens) {
                        c.restore(hit);
                    }
                }
                _ if below(100) == 0 => c.clear(),
                _ => {}
            }
            let whole = c.snap.oldest();
            assert_eq!(whole, c.snap.scan_oldest(), "step {step}");
            let leaf = c.pages.oldest_leaf(None);
            assert_eq!(leaf, c.pages.scan_oldest_leaf(None), "step {step}");
            let protect = leaf.map(|(_, h)| h);
            assert_eq!(c.pages.oldest_leaf(protect), c.pages.scan_oldest_leaf(protect), "step {step}");
            most = most.max(c.len());
        }
        assert!(most > 4, "the run held several entries at once ({most})");
    }
}

#[test]
fn regression_a_recurrent_entry_keeps_and_counts_every_tensor_of_its_state() {
    // A hybrid model's `recurrent` is longer than its layers: the causal convs' last rows
    // follow the layers' own entries. All of it is restored, and paid for from the budget.
    let layers = vec![Some(Tensor::f32(vec![1, 2, 2], vec![0.25; 4])), None];
    let history = vec![Some(Tensor::f32(vec![3, 16], (0..48).map(|i| i as f32).collect()))];
    let cached = |recurrent| {
        let mut c = PrefixCache::with_page_tokens(1 << 20, P);
        c.insert_owned(vec![1, 2, 3, 4, 5], state(5, recurrent), Logits { values: vec![0.5] });
        c
    };
    let mut c = cached([layers.clone(), history.clone()].concat());
    assert_eq!(c.used_bytes() - cached(layers).used_bytes(), 48 * 4);
    let hit = c.lookup(&[1, 2, 3, 4, 5, 6]).unwrap();
    let (state, _) = c.restore(hit).unwrap();
    assert_eq!((state.n, state.host().unwrap().recurrent.len()), (5, 3));
    let kept = state.host().unwrap().recurrent[2].as_ref().unwrap();
    assert_eq!(kept.shape, [3, 16]);
    assert_eq!(kept.as_f32().unwrap(), history[0].as_ref().unwrap().as_f32().unwrap());
}
