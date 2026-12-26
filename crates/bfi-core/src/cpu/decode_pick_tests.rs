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
fn regression_a_stall_on_the_default_alone_does_not_choose_another_step() {
    // regression: the median alone decided, so three stalled samples of the default out of
    // five handed the shape to a step that is much slower on some CPUs.
    let (mut p, mut seen) = (Picker::new(2), 0);
    drive(&mut p, 2 * WINDOW, |c, _| {
        if c == 1 {
            return 1150;
        }
        seen += 1;
        if seen <= 3 { 1200 } else { 1000 }
    });
    assert_eq!((p.tracks[0].median(), p.tracks[1].median()), (Some(1200), Some(1150)));
    assert_eq!(p.best, 0);
}

#[test]
fn regression_a_step_that_loses_its_lead_gives_way_to_the_default() {
    // regression: a step once chosen stayed until another was faster by the margin, so on a
    // tie it, not the default, went on running.
    let mut p = Picker::new(2);
    drive(&mut p, 2 * WINDOW, |c, _| [1000, 900][c]);
    assert_eq!(p.best, 1);
    drive(&mut p, WINDOW * (RECHECK as usize + 2), |c, _| [1000, 995][c]);
    assert_eq!(p.best, 0);
}

#[test]
fn regression_two_stalled_samples_do_not_drop_the_default() {
    // regression: the default's first two samples stalled, it was dropped on them, and the
    // slower step (1150 against a true 1000) ran until the next recheck.
    let (mut p, mut seen) = (Picker::new(2), 0);
    drive(&mut p, 2 * WINDOW, |c, _| {
        if c == 1 {
            return 1150;
        }
        seen += 1;
        if seen <= DROP_AFTER { 1500 } else { 1000 }
    });
    assert_eq!((p.best, p.tracks[0].seen), (0, WINDOW));
}

#[test]
fn regression_a_lead_near_the_winning_margin_does_not_come_and_go() {
    // regression: one margin to win and to stay, so a step 3.5% faster flipped with the noise
    // of the rechecks. Here its lead swings between 1.5% and 4%.
    let mut p = Picker::new(2);
    drive(&mut p, 2 * WINDOW, |c, _| [1000, 960][c]);
    assert_eq!(p.best, 1);
    for round in 0..20 {
        let ns = if (round / WINDOW) % 2 == 0 { 985 } else { 960 };
        drive(&mut p, RECHECK as usize + 2, |c, _| [1000, ns][c]);
        assert_eq!(p.best, 1, "recheck {round}");
    }
}

#[test]
fn regression_when_the_choice_loses_its_lead_the_best_other_step_takes_over() {
    // regression: the default came back even where a third step was faster than it. Step 2 is
    // within the margin of step 1's old time, so only step 1's loss lets it in.
    let mut p = Picker::new(3);
    drive(&mut p, 3 * WINDOW, |c, _| [1000, 900, 920][c]);
    assert_eq!(p.best, 1);
    // The third recheck moves step 1's median: the round that ends its lead already picks step 2.
    drive(&mut p, 3 * (RECHECK as usize + 3), |c, _| [1000, 1000, 920][c]);
    assert_eq!(p.best, 2);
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
fn regression_two_interleaved_sessions_time_every_candidate() {
    // regression: a turn was used up by its record, so two sessions that both started a
    // region before either ended ran one candidate twice and skipped the next.
    for n in 2..=MAX_STEPS {
        let mut p = Picker::new(n);
        for _ in 0..n * WINDOW {
            let (a, b) = (p.next(), p.next());
            assert!(!b.1, "one sample out at a time");
            assert!(b.0 == p.best);
            assert!(a.1);
            p.record(a.0, 1000);
        }
        assert!(!p.settling);
        assert!(p.tracks[..n].iter().all(|t| t.seen == WINDOW), "{n} candidates");
    }
}

#[test]
fn a_turn_without_a_sample_is_given_again_and_never_blocks_the_shape() {
    let mut p = Picker::new(2);
    // Every second turn is lost (a busy team, a panicked region).
    for r in 0..4 * WINDOW {
        let (c, timed) = p.next();
        assert!(timed);
        if r % 2 == 0 { p.miss() } else { p.record(c, [1000, 900][c]) }
    }
    assert!(!p.settling);
    assert_eq!((p.best, p.tracks[0].seen, p.tracks[1].seen), (1, WINDOW, WINDOW));
    // No turn ever gives a sample: the round still ends, on the default.
    let mut p = Picker::new(2);
    let mut turns = 0;
    while p.next().1 {
        turns += 1;
        p.miss();
    }
    assert_eq!((turns, p.best, p.settling, p.out), (4 * WINDOW, 0, false, false));
}

#[test]
fn a_dropped_or_unclean_choice_gives_its_turn_back() {
    let shape = Shape::of([Part { job: 0, type_id: 1, row_bytes: 1, rows: 7_654_321, ..Part::default() }].into_iter(), 1);
    let Some(key) = shape.filter(|_| forced().is_none()) else { return };
    let choice = choose(shape, 2);
    let first = choice.candidate;
    drop(choice);
    for clean in [false, true] {
        let choice = choose(shape, 2);
        assert_eq!(choice.candidate, first, "the lost turn comes again");
        assert!(choice.timed.is_some());
        choice.finish(clean);
    }
    let (settled, seen) = samples_of(&key).unwrap();
    assert!(!settled);
    assert_eq!((seen[first], seen.iter().sum::<usize>()), (1, 1), "only the clean region is a sample");
}

#[test]
fn a_forced_step_runs_where_the_type_lists_it_and_the_first_elsewhere() {
    use DecodeStep::{Rows, RowsAhead, Tile, TileAhead};
    const TILES: &[DecodeStep] = &[Tile, TileAhead];
    const PASSES: &[DecodeStep] = &[Rows, RowsAhead];
    for (c, &pass) in PASSES.iter().enumerate() {
        assert_eq!(step_under(Some(TileAhead), TILES, c), TileAhead);
        assert_eq!(step_under(Some(TileAhead), PASSES, c), Rows);
        assert_eq!(step_under(None, PASSES, c), pass);
    }
    assert_eq!(step_under(None, TILES, 2), Tile, "a type with fewer candidates runs its first");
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
    let (a, b) = (Part { job: 0, type_id: 12, row_bytes: 576, rows: 2048, ..Part::default() }, Part { job: 0, type_id: 14, row_bytes: 840, rows: 1024, ..Part::default() });
    let of = |v: &[Part], t| Shape::of(v.iter().copied(), t);
    assert_eq!(of(&[a, b], 4), of(&[a, b], 4));
    assert_ne!(of(&[a, b], 4), of(&[b, a], 4));
    assert_ne!(of(&[a, b], 4), of(&[a, b], 2));
    assert_ne!(of(&[a], 4), of(&[a, a], 4));
    assert_ne!(of(&[a, a], 4), of(&[a, Part { job: 1, ..a }], 4), "one SwiGLU job is not two store jobs");
    let grouped = Part { steps: crate::simd::decode_step::GROUP_STEPS, ..a };
    assert_ne!(of(&[a], 4), of(&[grouped], 4), "groups and GGUF rows run different kernels");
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
    let shape = Shape::of([Part { job: 0, type_id: bfi_gguf::TYPE_Q8_0, row_bytes: 1088, rows: 3072, ..Part::default() }].into_iter(), 4).unwrap();
    let l = line(&shape, &p);
    assert!(l.contains("3072 rows x 1088 B; 4 threads]"), "{l}");
    assert!(l.contains("1 regions timed, 0.00 ms extra"), "{l}");
    assert!(!l.contains('|'), "never read as a table row: {l}");
}
