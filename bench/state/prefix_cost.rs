// Branch-only: prefix-cache restore and insert, 4 layers of 2 heads of 64, f32, 4096 context.
use bfi_core::DType;
use bfi_models::{Logits, SeqState, StateLayout};

use crate::PrefixCache;

#[path = "count.rs"]
mod count;
use count::cost;

fn state(n: usize) -> SeqState {
    let layout = StateLayout {
        n_layer: 4,
        n_ctx: 4096,
        n_head_kv: 2,
        head_dim: 64,
        n_recurrent: 0,
        recurrent_shape: [0; 3],
        kv_dtype: DType::F32,
    };
    let mut s = SeqState::allocate(&layout);
    s.n = n;
    s
}

#[test]
fn state_cost() {
    let logits = || Logits { values: vec![0.5; 1000] };
    for n in [64usize, 512, 4096] {
        let ids: Vec<u32> = (0..n as u32).collect();
        let mut longer = ids.clone();
        longer.push(9);
        for (mode, page) in [("whole", 0), ("paged", 64)] {
            let mut cache = PrefixCache::with_page_tokens(1 << 30, page);
            cache.insert_copy(&ids, &state(n), &logits());
            let hit = cache.lookup(&longer).unwrap();
            assert_eq!(hit.restore, n);
            cost(&format!("restore {mode}"), n, 60, || (), |()| drop(std::hint::black_box(cache.restore(hit))));
            let held = state(n);
            let fresh = || PrefixCache::with_page_tokens(1 << 30, page);
            cost(&format!("insert copy {mode}"), n, 60, fresh, |mut c| c.insert_copy(&ids, &held, &logits()));
        }
    }
}
