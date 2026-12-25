//! Which decode step (`simd::decode_step`) a one-token region runs, chosen by timing the
//! regions themselves.
//!
//! Every candidate gives the same bits, but which is fastest depends on the CPU's memory
//! system: software prefetch makes every type faster on a Xeon 6975P-C, while on a
//! Neoverse-N2 it makes `Q1_0` faster, `Q8_0` slower and, with these tiles, `Q4_K` slower
//! (Qwen3-0.6B Q4_K_M: 67.07 against 72.85 tok/s forced; bench-engines run 51746051569,
//! docs/bench/decode-steps-2026-12-25.md). Interleaved weights split the same way
//! (docs/bench/weight-layout-2026-12-25.md). So there is no CPU list: the first regions of each
//! shape run the candidates in turn, timed, and the shape keeps the fastest.
//!
//! - **Key**: the region's shape ([`Shape`]): each weight's type, row bytes, row count and
//!   job, and the thread count. Two samples of one key read the same number of bytes in
//!   the same split, so their times compare directly. A region that mixes types
//!   (`Q4_K` with `Q6_K`) runs candidate `i` of each.
//! - **Settling**: [`WINDOW`] samples per candidate, interleaved; one that is
//!   [`DROP_RATIO`] slower after [`DROP_AFTER`] samples is dropped early, but never the first
//!   listed step, the default: two stalled samples must not hand its place away. The default
//!   runs unless another's median and fastest sample are both lower by [`WIN_MARGIN`], and
//!   runs again when that lead falls under [`STAY_MARGIN`]: a tie, or a stall that hit only
//!   one of them, leaves the default.
//! - **Concurrent sessions**: a shape has at most one sample out at a time; a region that
//!   starts meanwhile runs the current choice untimed. A region that ran on rayon because
//!   another session held the team is not a sample, nor is one that panicked.
//! - **Recovery**: every [`RECHECK`] regions of the shape, each candidate runs once more.
//!   The medians cover the last [`WINDOW`] samples, so a choice made in a noisy moment is
//!   outvoted by later rechecks.
//! - **Cost**: a sample is a region the decode had to run anyway, so the price is only the
//!   slower candidates' extra time; it does not grow with the number of layers, and no
//!   weight byte is read twice. [`report`] states it.
//!
//! `BFI_DECODE_STEP=<name>` (`DecodeStep::name`) forces one step for every type that lists
//! it, with no timing. A table with one candidate (wasm, scalar) never reads the clock.

use std::sync::OnceLock;
use std::time::Instant;

use parking_lot::Mutex;

use crate::simd::decode_step::DecodeStep;

/// Most candidates a type lists.
const MAX_STEPS: usize = DecodeStep::ALL.len();
/// Samples a candidate's median covers.
const WINDOW: usize = 5;
/// Fewest samples before a candidate can replace the current choice.
const MIN_SAMPLES: usize = 3;
/// Samples after which a clearly slower candidate leaves the settling phase.
const DROP_AFTER: usize = 2;
const DROP_RATIO: f64 = 1.25;
/// How much faster than the current choice a candidate must be to replace it
/// ([`Picker::leads`]).
const WIN_MARGIN: f64 = 0.03;
/// How much faster than the default the choice must remain to stay: less than to win, so a
/// step that is faster by about [`WIN_MARGIN`] does not come and go with the rechecks.
const STAY_MARGIN: f64 = 0.01;
/// Regions of a shape between two rechecks.
const RECHECK: u32 = 512;

/// One candidate's last [`WINDOW`] times.
#[derive(Clone, Copy, Default)]
struct Track {
    ns: [u64; WINDOW],
    /// Samples ever taken.
    seen: usize,
}

impl Track {
    fn push(&mut self, ns: u64) {
        self.ns[self.seen % WINDOW] = ns;
        self.seen += 1;
    }

    fn held(&self) -> &[u64] {
        &self.ns[..self.seen.min(WINDOW)]
    }

    fn median(&self) -> Option<u64> {
        let mut v = self.ns;
        let v = &mut v[..self.seen.min(WINDOW)];
        v.sort_unstable();
        v.get(v.len() / 2).copied()
    }

    fn min(&self) -> Option<u64> {
        self.held().iter().min().copied()
    }
}

/// The selection for one shape. Pure: times come in through [`Picker::record`].
struct Picker {
    /// Candidates.
    n: usize,
    best: usize,
    /// Turns not yet handed out in the current round; 0 = running `best` untimed.
    left: usize,
    /// Whether a turn is handed out and not yet back ([`Picker::record`] / [`Picker::miss`]).
    out: bool,
    /// Turns of the current round that came back without a sample and were given again.
    missed: usize,
    /// Whether the first round is still running (only it drops candidates).
    settling: bool,
    idle: u32,
    tracks: [Track; MAX_STEPS],
    timed: u64,
    timed_ns: u64,
}

impl Picker {
    fn new(n: usize) -> Self {
        assert!((1..=MAX_STEPS).contains(&n), "{n} decode candidates");
        Picker {
            n,
            best: 0,
            left: if n > 1 { n * WINDOW } else { 0 },
            out: false,
            missed: 0,
            settling: true,
            idle: 0,
            tracks: [Track::default(); MAX_STEPS],
            timed: 0,
            timed_ns: 0,
        }
    }

    /// The next region's candidate, and whether it is a sample: then the caller owes one
    /// [`Picker::record`] or [`Picker::miss`], and until it comes every other region runs
    /// `best` untimed.
    fn next(&mut self) -> (usize, bool) {
        if self.out {
            return (self.best, false);
        }
        while self.left > 0 {
            self.left -= 1;
            let c = self.left % self.n;
            if !self.dropped(c) {
                self.out = true;
                return (c, true);
            }
            self.close_round();
        }
        if self.n > 1 {
            self.idle += 1;
            if self.idle >= RECHECK {
                self.idle = 0;
                self.left = self.n;
                self.missed = 0;
            }
        }
        (self.best, false)
    }

    fn record(&mut self, c: usize, ns: u64) {
        self.tracks[c].push(ns);
        self.timed += 1;
        self.timed_ns += ns;
        self.out = false;
        self.close_round();
    }

    /// The turn gave no sample. It is given again, up to [`WINDOW`] times per candidate a
    /// round, so a shape that never gets a clean sample still leaves the round.
    fn miss(&mut self) {
        self.out = false;
        if self.missed < self.n * WINDOW {
            self.missed += 1;
            self.left += 1;
        }
        self.close_round();
    }

    /// Decide once every turn of the round is back.
    fn close_round(&mut self) {
        if self.left == 0 {
            self.settling = false;
            self.decide();
        }
    }

    /// Whether the settling phase has seen enough of `c` (never of the default).
    fn dropped(&self, c: usize) -> bool {
        let floor = |c: usize| self.tracks[c].min().filter(|_| self.tracks[c].seen >= DROP_AFTER);
        let fastest = (0..self.n).filter_map(floor).min();
        self.settling
            && c != 0
            && matches!((floor(c), fastest), (Some(own), Some(best)) if own as f64 > DROP_RATIO * best as f64)
    }

    fn decide(&mut self) {
        if self.best != 0 && !self.leads(self.best, 0, STAY_MARGIN) {
            self.best = 0;
        }
        let faster = (0..self.n)
            .filter(|&c| self.tracks[c].seen >= MIN_SAMPLES && self.leads(c, self.best, WIN_MARGIN))
            .min_by_key(|&c| self.tracks[c].median());
        if let Some(c) = faster {
            self.best = c;
        }
    }

    /// Whether `c` is faster than `other` by `margin` in the median AND in the fastest sample.
    /// A stall only adds time, so one that hit most of `other`'s samples moves its median and
    /// not its fastest: that is no lead for `c`.
    fn leads(&self, c: usize, other: usize, margin: f64) -> bool {
        let less = |a: Option<u64>, b: Option<u64>| matches!((a, b), (Some(a), Some(b)) if (a as f64) < (1.0 - margin) * b as f64);
        let (c, other) = (&self.tracks[c], &self.tracks[other]);
        less(c.median(), other.median()) && less(c.min(), other.min())
    }

    /// What the timed regions took beyond the chosen candidate's median.
    fn extra_ns(&self) -> u64 {
        self.timed_ns.saturating_sub(self.timed * self.tracks[self.best].median().unwrap_or(0))
    }
}

/// One weight of a region, as its key holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(super) struct Part {
    /// The region's job that reads it: gate and up in one SwiGLU job are split over the
    /// tasks unlike the same two weights in two jobs.
    pub job: usize,
    pub type_id: u32,
    pub row_bytes: usize,
    pub rows: usize,
    /// The steps it lists: a weight in groups and one in GGUF rows are two keys.
    pub steps: &'static [DecodeStep],
}

/// Most weights of a region that is timed: `Q`, `K`, `V` and a gate in a qwen35 layer.
const MAX_PARTS: usize = 4;

/// A region's key: its weights, and the threads it is split over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    parts: [Part; MAX_PARTS],
    threads: usize,
}

impl Shape {
    /// `None` when the region has more weights than a key holds.
    pub(super) fn of(weights: impl Iterator<Item = Part>, threads: usize) -> Option<Self> {
        let mut parts = [Part::default(); MAX_PARTS];
        for (i, p) in weights.enumerate() {
            *parts.get_mut(i)? = p;
        }
        Some(Shape { parts, threads })
    }

    fn weights(&self) -> impl Iterator<Item = &Part> {
        self.parts.iter().filter(|p| p.rows > 0)
    }
}

static PICKERS: Mutex<Vec<(Shape, Picker)>> = Mutex::new(Vec::new());

/// One region's choice; [`Choice::finish`] after the region ran. Dropped without it (the
/// region panicked), a sample is given back as missed.
pub(super) struct Choice {
    /// The candidate's index; a type with fewer candidates runs its first.
    pub candidate: usize,
    timed: Option<(Shape, Instant)>,
}

/// The candidate for a region of `shape` whose types list up to `n` steps.
pub(super) fn choose(shape: Option<Shape>, n: usize) -> Choice {
    let (Some(shape), true) = (shape, n > 1 && forced().is_none()) else {
        return Choice { candidate: 0, timed: None };
    };
    let (candidate, timed) = {
        let mut pickers = PICKERS.lock();
        let i = pickers.iter().position(|(s, _)| *s == shape).unwrap_or_else(|| {
            pickers.push((shape, Picker::new(n)));
            pickers.len() - 1
        });
        pickers[i].1.next()
    };
    Choice { candidate, timed: timed.then(|| (shape, Instant::now())) }
}

impl Choice {
    /// The region ran; `clean` = on the threads its shape normally runs on
    /// (`par::for_each_index`).
    pub(super) fn finish(mut self, clean: bool) {
        let candidate = self.candidate;
        if let Some((shape, start)) = self.timed.take() {
            let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            with_picker(&shape, |p| if clean { p.record(candidate, ns) } else { p.miss() });
        }
    }
}

impl Drop for Choice {
    fn drop(&mut self) {
        if let Some((shape, _)) = self.timed.take() {
            with_picker(&shape, Picker::miss);
        }
    }
}

fn with_picker<R>(shape: &Shape, f: impl FnOnce(&mut Picker) -> R) -> Option<R> {
    PICKERS.lock().iter_mut().find(|(s, _)| s == shape).map(|(_, p)| f(p))
}

/// Whether `shape` left its first round, and how many samples each candidate has.
#[cfg(test)]
pub(super) fn samples_of(shape: &Shape) -> Option<(bool, Vec<usize>)> {
    with_picker(shape, |p| (!p.settling, p.tracks[..p.n].iter().map(|t| t.seen).collect()))
}

/// The step a type runs as candidate `candidate` of its `steps`, under `BFI_DECODE_STEP`.
pub(super) fn step_of(steps: &'static [DecodeStep], candidate: usize) -> DecodeStep {
    step_under(forced(), steps, candidate)
}

/// `steps[candidate]`, or the `forced` step where the type lists it (else its first).
fn step_under(forced: Option<DecodeStep>, steps: &'static [DecodeStep], candidate: usize) -> DecodeStep {
    match forced {
        Some(f) if steps.contains(&f) => f,
        Some(_) => steps[0],
        None => steps.get(candidate).copied().unwrap_or(steps[0]),
    }
}

/// `BFI_DECODE_STEP`, read once per process.
fn forced() -> Option<DecodeStep> {
    static FORCED: OnceLock<Option<DecodeStep>> = OnceLock::new();
    *FORCED.get_or_init(|| {
        // A value that is not Unicode is reported as an unknown name, not taken as unset.
        let value = std::env::var_os("BFI_DECODE_STEP")?.to_string_lossy().into_owned();
        parse_step(&value).unwrap_or_else(|| {
            let names = DecodeStep::ALL.map(DecodeStep::name).join(", ");
            eprintln!("bfi: BFI_DECODE_STEP={value:?} is not one of auto, {names}; ignored");
            None
        })
    })
}

/// `Some(None)` for `auto`, `None` for an unknown name.
fn parse_step(value: &str) -> Option<Option<DecodeStep>> {
    let value = value.trim();
    if value == "auto" {
        return Some(None);
    }
    DecodeStep::ALL.into_iter().find(|s| s.name() == value).map(Some)
}

/// One line per region shape this process has decoded: its weights and threads, the step
/// it runs, each candidate's median, and what the timing cost. No line has a `|`.
pub fn decode_step_report() -> Vec<String> {
    if let Some(f) = forced() {
        return vec![format!("decode steps: {} forced (BFI_DECODE_STEP)", f.name())];
    }
    PICKERS.lock().iter().map(|(s, p)| line(s, p)).collect()
}

fn line(shape: &Shape, p: &Picker) -> String {
    let weights: Vec<String> = shape
        .weights()
        .map(|w| {
            let name = bfi_gguf::lookup_type(w.type_id).map_or("?", |t| t.name);
            format!("{name} {} rows x {} B", w.rows, w.row_bytes)
        })
        .collect();
    let steps = |c: usize| {
        let widest = shape.weights().map(|w| w.steps).max_by_key(|s| s.len());
        widest.and_then(|s| s.get(c)).map_or("?", |s| s.name())
    };
    let medians: Vec<String> = (0..p.n)
        .map(|c| match p.tracks[c].median() {
            Some(ns) => format!("{} {:.1} us", steps(c), ns as f64 / 1e3),
            None => format!("{} untimed", steps(c)),
        })
        .collect();
    format!(
        "decode step [{}; {} threads]: {}{} ({}); {} regions timed, {:.2} ms extra",
        weights.join(" + "),
        shape.threads,
        steps(p.best),
        if p.settling { " (settling)" } else { "" },
        medians.join(", "),
        p.timed,
        p.extra_ns() as f64 / 1e6
    )
}

#[cfg(test)]
#[path = "decode_pick_tests.rs"]
mod tests;
