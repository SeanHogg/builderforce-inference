//! The selection against scripted times (never a real clock).

use super::*;

/// Run `regions` regions of a shape whose candidate `c` takes `time(c, region)` ns; returns
/// the candidate each region ran.
fn drive(p: &mut Picker, regions: usize, mut time: impl FnMut(usize, usize) -> u64) -> Vec<usize> {
    (0..regions)
        .map(|r| {
            let (c, timed) = p.next();
            if timed {
                p.record(c, time(c, r));
            }
            c
        })
        .collect()
}

#[test]
fn the_fastest_candidate_is_kept_whatever_its_place() {
    for n in 2..=MAX_STEPS {
        for fast in 0..n {
            let mut p = Picker::new(n);
            let ran = drive(&mut p, n * WINDOW + 10, |c, _| if c == fast { 900 } else { 1000 });
            assert_eq!(p.best, fast, "{n} candidates");
            assert!(ran[n * WINDOW..].iter().all(|&c| c == fast), "{n} candidates: {ran:?}");
        }
    }
}

#[test]
fn the_default_stays_unless_a_candidate_wins_by_the_margin() {
    let mut p = Picker::new(2);
    drive(&mut p, 20, |c, _| [1000, 980][c]);
    assert_eq!(p.best, 0, "2% is inside the margin");
    let mut p = Picker::new(2);
    drive(&mut p, 20, |c, _| [1000, 960][c]);
    assert_eq!(p.best, 1, "4% is not");
}

#[test]
fn a_much_slower_candidate_is_dropped_after_two_samples() {
    let mut p = Picker::new(4);
    let mut ran = [0usize; 4];
    drive(&mut p, 4 * WINDOW, |c, _| {
        ran[c] += 1;
        [1000, 1000, 2000, 3000][c]
    });
    assert_eq!(ran, [WINDOW, WINDOW, DROP_AFTER, DROP_AFTER]);
}

#[test]
fn two_noisy_samples_do_not_change_the_choice() {
    // Both of the first two samples of the fast candidate land on a stall that is short of
    // the drop ratio: the median of five ignores them.
    let (mut p, mut seen) = (Picker::new(2), 0);
    drive(&mut p, 2 * WINDOW, |c, _| {
        if c == 0 {
            return 1000;
        }
        seen += 1;
        if seen <= 2 { 1200 } else { 900 }
    });
    assert_eq!(p.best, 1);
}

#[test]
fn regression_a_choice_made_in_a_noisy_moment_is_corrected_by_the_rechecks() {
    // Candidate 1 is truly faster, but the whole settling phase saw it stalled (and dropped
    // it). Each recheck adds one honest sample.
    let mut p = Picker::new(2);
    drive(&mut p, 2 * WINDOW, |c, _| [1000, 5000][c]);
    assert_eq!(p.best, 0);
    // Three honest samples outvote the two stalled ones.
    drive(&mut p, 3 * (RECHECK as usize + 2), |c, _| [1000, 800][c]);
    assert_eq!(p.best, 1);
}

#[test]
fn a_settled_shape_times_one_round_per_recheck_only() {
    let n = 4;
    let mut p = Picker::new(n);
    drive(&mut p, n * WINDOW, |_, _| 1000);
    let before = p.timed;
    drive(&mut p, 10 * (RECHECK as usize + n), |_, _| 1000);
    assert_eq!(p.timed - before, 10 * n as u64);
}

#[test]
fn one_candidate_is_never_timed() {
    let mut p = Picker::new(1);
    for _ in 0..2 * RECHECK {
        assert_eq!(p.next(), (0, false));
    }
}

#[test]
fn the_extra_time_counts_only_what_the_slower_candidates_added() {
    let mut p = Picker::new(2);
    drive(&mut p, 2 * WINDOW, |c, _| [1000, 1100][c]);
    assert_eq!(p.extra_ns(), WINDOW as u64 * 100);
}

#[test]
fn the_settling_cost_does_not_grow_with_the_regions_per_token() {
    // Complexity: the timed regions of a shape are bounded by the candidates, not by the
    // layers (regions) a token runs.
    for regions in [28, 280, 2800] {
        let mut p = Picker::new(4);
        drive(&mut p, regions, |_, _| 1000);
        let rechecks = (regions / RECHECK as usize) as u64;
        assert!(p.timed <= (4 * WINDOW) as u64 + 4 * rechecks, "{regions} regions: {} timed", p.timed);
    }
}

#[test]
fn a_shape_is_its_weights_in_order_and_the_threads() {
    let (a, b) = (Part { type_id: 12, row_bytes: 576, rows: 2048 }, Part { type_id: 14, row_bytes: 840, rows: 1024 });
    let of = |v: &[Part], t| Shape::of(v.iter().copied(), t);
    assert_eq!(of(&[a, b], 4), of(&[a, b], 4));
    assert_ne!(of(&[a, b], 4), of(&[b, a], 4));
    assert_ne!(of(&[a, b], 4), of(&[a, b], 2));
    assert_ne!(of(&[a], 4), of(&[a, a], 4));
    assert!(of(&[a; MAX_PARTS + 1], 4).is_none(), "too many weights to key");
}

#[test]
fn every_step_name_parses_back_and_an_unknown_one_does_not() {
    for s in DecodeStep::ALL {
        assert_eq!(parse_step(s.name()), Some(Some(s)));
    }
    assert_eq!(parse_step(" auto "), Some(None));
    assert_eq!(parse_step("fastest"), None);
}

#[test]
fn the_report_line_names_the_weights_the_choice_and_the_cost() {
    let mut p = Picker::new(1);
    p.record(0, 2_000_000);
    let shape = Shape::of([Part { type_id: bfi_gguf::TYPE_Q8_0, row_bytes: 1088, rows: 3072 }].into_iter(), 4).unwrap();
    let l = line(&shape, &p);
    assert!(l.contains("3072 rows x 1088 B; 4 threads]"), "{l}");
    assert!(l.contains("1 regions timed, 0.00 ms extra"), "{l}");
    assert!(!l.contains('|'), "never read as a table row: {l}");
}
