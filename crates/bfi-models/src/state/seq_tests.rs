//! What a [`SeqState`] offers whatever its memory is: capabilities, checkpoints, snapshots,
//! pages, and an error instead of a guess for memory that is not the host's.

use super::*;
use crate::tutil;

const CTX: usize = 8;

fn layout(n_recurrent: usize) -> StateLayout {
    StateLayout {
        n_layer: 2,
        n_ctx: CTX,
        n_head_kv: 1,
        head_dim: 2,
        kv_values: KvValues::Separate,
        n_recurrent,
        recurrent_shape: if n_recurrent > 0 { [1, 2, 2] } else { [0, 0, 0] },
        kv_dtype: DType::F32,
    }
}

/// `n` tokens; K row `i` of layer `l` is `[10 l + i + 1, 0]`, V its negative.
fn filled(n: usize, n_recurrent: usize) -> SeqState {
    let mut s = SeqState::allocate(&layout(n_recurrent));
    s.n = n;
    let host = s.host_mut().unwrap();
    for (l, (k, v)) in host.k.iter_mut().zip(&mut host.v).enumerate() {
        for i in 0..n {
            let x = (10 * l + i + 1) as f32;
            k.as_f32_mut().unwrap()[2 * i] = x;
            v.as_f32_mut().unwrap()[2 * i] = -x;
        }
    }
    s
}

fn kv(s: &SeqState) -> Vec<Vec<f32>> {
    let host = s.host().unwrap();
    host.k.iter().chain(&host.v).map(|t| tutil::as_f32(t).unwrap().to_vec()).collect()
}

fn memory(s: &SeqState) -> f32 {
    tutil::as_f32(s.host().unwrap().recurrent[0].as_ref().unwrap()).unwrap()[0]
}

fn remember(s: &mut SeqState, x: f32) {
    let memory = &mut s.host_mut().unwrap().recurrent[0];
    *memory = Some(tutil::f32_tensor(vec![1, 2, 2], vec![x; 4]));
}

/// Memory that is not the host's and can do nothing.
struct Elsewhere;

impl SeqStore for Elsewhere {
    fn caps(&self) -> StateCaps {
        StateCaps { rewind: Rewind::No, snapshot: Snapshot::No }
    }
    fn snapshot(&self, _: usize) -> Option<Box<dyn StateRows>> {
        None
    }
    fn into_snapshot(self: Box<Self>, _: usize) -> Option<Box<dyn StateRows>> {
        None
    }
    fn snapshot_bytes(&self, _: usize) -> usize {
        0
    }
    fn can_page(&self, _: usize) -> bool {
        false
    }
    fn page(&self, _: usize, _: Range<usize>) -> Option<Box<dyn StateRows>> {
        None
    }
    fn checkpoint(&self) -> anyhow::Result<Option<Saved>> {
        Ok(Some(Box::new(())))
    }
    fn roll_back(&mut self, saved: Saved) -> bool {
        saved.is::<()>()
    }
    fn clear(&mut self) {}
}

#[test]
fn a_layout_declares_what_its_state_can_do_before_one_is_allocated() {
    for (n_recurrent, rewind) in [(0, Rewind::InPlace), (1, Rewind::No)] {
        let want = StateCaps { rewind, snapshot: Snapshot::Host };
        assert_eq!(layout(n_recurrent).caps(), want);
        assert_eq!(filled(3, n_recurrent).caps(), want);
        assert_eq!(filled(3, n_recurrent).snapshot().unwrap().caps(), want, "its snapshot keeps them");
    }
}

#[test]
fn a_kv_state_rolls_back_in_place_and_saves_nothing_for_it() {
    let mut s = filled(3, 0);
    let from = s.checkpoint().unwrap();
    assert!(from.saved.is_none(), "no copy");
    s.n = 7;
    assert_eq!(s.roll_back(from, 5).unwrap(), 5);
    assert_eq!(s.n, 5);
}

#[test]
fn a_recurrent_state_rolls_back_to_the_checkpoint_and_says_so() {
    let mut s = filled(3, 1);
    remember(&mut s, 1.0);
    let from = s.checkpoint().unwrap();
    remember(&mut s, 2.0);
    s.n = 7;
    assert_eq!(s.roll_back(from, 5).unwrap(), 3, "tokens 3..5 have to be forwarded again");
    assert_eq!((s.n, memory(&s)), (3, 1.0));
}

#[test]
fn regression_starting_over_zeroes_the_memory_in_place() {
    // regression: it allocated the memory anew, which ends the process when that is refused.
    let mut s = filled(3, 1);
    remember(&mut s, 2.0);
    let at = |s: &SeqState| tutil::as_f32(s.host().unwrap().recurrent[0].as_ref().unwrap()).unwrap().as_ptr();
    let before = at(&s);
    s.rewind_or_clear(0);
    assert_eq!(at(&s), before, "the same allocation");
    let host = s.host().unwrap();
    assert!(host.recurrent.iter().flatten().all(|t| tutil::as_f32(t).unwrap() == [0.0; 4]));
}

#[test]
fn rolling_back_nothing_keeps_what_was_forwarded() {
    let mut s = filled(3, 1);
    let from = s.checkpoint().unwrap();
    remember(&mut s, 2.0);
    s.n = 7;
    assert_eq!(s.roll_back(from, 7).unwrap(), 7);
    assert_eq!((s.n, memory(&s)), (7, 2.0));
}

#[test]
fn a_roll_back_outside_the_forwarded_tokens_or_to_a_foreign_checkpoint_is_an_error() {
    for keep in [2, 8] {
        let mut s = filled(3, 0);
        let from = s.checkpoint().unwrap();
        s.n = 7;
        assert!(s.roll_back(from, keep).is_err(), "{keep}");
        assert_eq!(s.n, 7, "unchanged");
    }
    let foreign = SeqState::new(3, Box::new(Elsewhere)).checkpoint().unwrap();
    let mut s = filled(7, 1);
    remember(&mut s, 2.0);
    assert!(s.roll_back(foreign, 5).is_err());
    assert_eq!((s.n, memory(&s)), (7, 2.0), "unchanged");
}

#[test]
fn a_snapshot_copied_or_moved_restores_the_used_rows_at_full_capacity() {
    for n_recurrent in [0, 1] {
        let s = filled(3, n_recurrent);
        let want = kv(&s);
        let bytes = 4 * 3 * 2 * 4 + n_recurrent * 2 * 4 * 4;
        assert_eq!(s.snapshot_bytes(3), bytes, "4 tensors of 3 rows of 2, and 2 layers' memories");
        for rows in [s.snapshot().unwrap(), filled(3, n_recurrent).into_snapshot().unwrap()] {
            assert_eq!(rows.bytes(), bytes);
            let back = rows.restore(3).unwrap();
            assert_eq!(back.n, 3);
            assert_eq!(kv(&back), want);
            assert_eq!(back.host().unwrap().recurrent.iter().flatten().count(), 2 * n_recurrent);
        }
    }
}

#[test]
fn pages_join_into_the_sequence_they_were_cut_from() {
    let s = filled(6, 0);
    assert!(s.can_page());
    let pages: Vec<_> = [0..2, 2..4, 4..6].into_iter().map(|r| s.page(r).unwrap()).collect();
    assert!(pages.iter().all(|p| p.bytes() == 4 * 2 * 2 * 4));
    let pages: Vec<&dyn StateRows> = pages.iter().map(|p| &**p).collect();
    let back = pages[2].join(&pages, 6).unwrap();
    assert_eq!((back.n, kv(&back)), (6, kv(&s)));
    let start = pages[1].join(&pages[..2], 4).unwrap();
    assert_eq!((start.n, kv(&start)), (4, kv(&filled(4, 0))), "a run that stops early");
}

#[test]
fn a_state_whose_values_are_in_its_key_rows_has_no_value_tensor_anywhere() {
    let alone = StateLayout { kv_values: KvValues::InKeyRow, ..layout(0) };
    assert_eq!(alone.bytes(2, 0).unwrap() * 2, layout(0).bytes(2, 0).unwrap());
    let mut s = SeqState::allocate(&alone);
    s.n = 6;
    for (l, k) in s.host_mut().unwrap().k.iter_mut().enumerate() {
        k.as_f32_mut().unwrap()[..12].iter_mut().enumerate().for_each(|(i, x)| *x = (100 * l + i) as f32);
    }
    let want = kv(&s);
    assert_eq!(want.len(), 2, "a tensor a layer");
    assert_eq!(s.snapshot_bytes(6), 2 * 6 * 2 * 4);
    assert_eq!(kv(&s.snapshot().unwrap().restore(6).unwrap()), want);
    assert!(s.can_page());
    let pages = [0..2, 2..4, 4..6].map(|r| s.page(r).unwrap());
    let pages: Vec<&dyn StateRows> = pages.iter().map(|p| &**p).collect();
    assert_eq!(kv(&pages[2].join(&pages, 6).unwrap()), want);
    assert!(s.rewind(4));
    assert_eq!(kv(&s.into_snapshot().unwrap().restore(4).unwrap())[1][..8], want[1][..8]);
}

#[test]
fn pages_of_a_state_without_spare_rows_join_without_spare_rows() {
    let row = |x: f32| tutil::f32_tensor(vec![4, 1], vec![x; 4]);
    let s = SeqState::from_host(4, vec![row(1.0)], vec![row(2.0)], vec![None]);
    let first = s.page(0..2).unwrap();
    let back = first.join(&[&*first], 2).unwrap();
    assert_eq!(back.host().unwrap().k[0].shape, [2, 1]);
}

#[test]
fn a_recurrent_state_cannot_be_paged() {
    assert!(!filled(6, 1).can_page());
}

#[test]
fn memory_elsewhere_is_an_error_for_a_cpu_model_and_not_a_guess() {
    let mut s = SeqState::new(3, Box::new(Elsewhere));
    assert!(s.host().is_err());
    assert!(s.host_mut().is_err());
    assert!(!s.rewind(1));
    assert!(s.snapshot().is_none() && !s.can_page() && s.page(0..1).is_none());
    assert!(s.into_snapshot().is_none());
}
