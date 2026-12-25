// How close bfi is to the exact answer, next to llama.cpp, and what a differing greedy id means
// (bench/arch-parity.mjs, COM-G042). Pure functions: no process, no file, no network.
//
// A step is `{ id, top: [{ id, logprob }] }`: the id fed next and llama.cpp's most likely
// tokens before it, best first. Every engine is read on the SAME ids (teacher forcing), so
// step i always compares the same context.
//
// The reference is the same GGUF with its weights dequantized to float, run by llama.cpp: the
// same function without the 8-bit rounding of the activations that every quantized matmul does
// in both engines. That rounding is why two correct engines differ at all, by a tenth of a
// log-prob and more: a last-bit difference moves an activation over a rounding edge, and the
// step from there is 1/127 of its block's largest value. So the engines are not asked to agree
// with each other but to be equally close to the reference.
//
// The verdict rule (judge). Error = |log-prob - the reference's|, averaged over candidates.
//   identical     the greedy ids are the same and bfi's errors are within the limits.
//   drift         the ids are the same, but an error is over its limit: a mistake that keeps
//                 the order of the tokens (a missing final soft cap) shows only here.
//   within-noise  the ids differ, bfi's errors are within the limits, and so is what each
//                 differing choice overturns.
//   different     the ids differ and one of those is over its limit, or a number is missing.
//   unmeasured    there were no log-probs to judge by, whatever the ids. Does not pass.
// Two errors have a limit: the mean over the whole run, and the mean over each single step. A
// limit is ERROR_FACTORS x the largest such error among llama.cpp's own runs (the plain one and
// the CONTROLS), measured per model, prompt and run; a step's is never below the largest
// whole-run mean of any of them, since all of llama.cpp's runs can be lucky at one step, nor
// raised by one run alone beyond STEP_SUPPORT. A differing choice has a limit of its own,
// MAX_FLIP_MARGIN: one wrong candidate among ten hardly moves a step's mean. Before that,
// runsFault rejects llama.cpp runs and a reference that cannot be judged by.

/**
 * llama.cpp configurations that compute the same function by other kernels or another graph:
 * more draws of its rounding noise than the plain run alone. (The type of the KV cache is not
 * one: `-ctk f32 -ctv f32` gave the plain run's log-probs bit for bit on all five models.)
 */
export const CONTROLS = [
  { name: 'no-repack', args: ['--no-repack'], why: 'weights stay in GGUF row order: the plain dot kernels, not the interleaved or AMX ones' },
  { name: 'fa-off', args: ['-fa', 'off'], why: 'separate K·Q, softmax and V products in place of the fused flash-attention op' },
];

// How much larger than llama.cpp's an error of bfi may be. Both engines round the activations to
// the same 8-bit formats, so a correct bfi's errors come from llama.cpp's distribution and the
// ratio of the two is 1 up to sampling. How far sampling takes it is read off llama.cpp alone:
// each distinct run judged against its other runs on that model, prompt and machine
// (parity-calibrate.mjs; bfi has no part in it). A factor is the smallest, on a grid of 0.25 for
// the mean and 1 for a step, that by a power-law fit to the largest 5% of those ratios fails a
// correct engine in at most 0.01 of CI runs. From five CI runs, 5 models x 5 prompts, on 2 CPUs:
//   mean: 120 ratios, none above 1.24. At 1.25 the fit gives 0.05 false failures per CI run (25
//     tests), at 1.5 0.0001. An error of bfi's own passes while it is below about
//     sqrt(1.5^2 - 1) = 1.1 times the rounding noise.
//   step: one step is one draw, so it varies far more. Of 3840 ratios 33 were above 2, one above
//     3 and none above 3.43. The fit gives 0.18 false failures per CI run (800 tests) at 4, 0.02
//     at 6 and 0.0095 at 7. It errs high: at 3 it expects four of the sample's ratios, not one.
// More models or prompts are more tests: with qwen35 (960) the fit gives 0.012 at 7, kept because
// it errs high. Calibrate again when adding any.
//   stepWarning: a step over it is reported and does not fail. 4 is as sharp as a limit can be
//     while a correct engine crosses it in no more than about one CI run in five by that fit.
// A max over single candidates has no limit. It is one draw of a heavy tail (llama.cpp's own
// ranged from 0.95 to 2.65 on gemma3 between CI runs), so it is wide where a step is fragile and
// flaky elsewhere. It is reported only. What that leaves out: one wrong candidate in a step is
// diluted by the other nine, and is seen when it is wrong by ten times the step's limit or often;
// and a step where llama.cpp itself is far off has a limit as wide.
export const ERROR_FACTORS = { mean: 1.5, step: 7, stepWarning: 4 };

/**
 * The largest mean error, in nats, of a llama.cpp run that still leaves a reference to judge by.
 * At 1 its probabilities are off by a factor e on average: that is another model, not rounding,
 * and a limit scaled from it would pass anything. Activation rounding gives below 0.5.
 */
export const MAX_REFERENCE_DISTANCE = 1;

/**
 * The largest mean error of one llama.cpp run over another's. They compute the same function, so
 * one much further off is broken, and would widen every limit of bfi's. The largest seen is 1.44.
 */
export const MAX_CONTROL_SPREAD = 1.75;

/**
 * How far one llama.cpp run may raise a step's scale: to this many times what its other distinct
 * runs have there. Of llama.cpp's own ratios 1% are above 2. Without it a control that is wrong
 * at one step gives bfi the same room there, while its whole-run mean stays in bounds.
 */
export const STEP_SUPPORT = 2;

/**
 * The most, in nats, by which the reference may prefer llama.cpp's token to the one bfi picks.
 * Rounding overturns near ties only: llama.cpp's controls, where they pick another token than the
 * plain run, overturned at most 0.98 in the calibration runs. 2 is twice that.
 */
export const MAX_FLIP_MARGIN = 2;

/** Tokens asked of llama.cpp per step: enough to find the other engine's choice among them. */
export const N_PROBS = 64;
/** The most likely tokens of each step whose log-probs are compared. */
export const CANDIDATES = 10;
// llama-server takes the softmax in f32, where exp() leaves the normal range near -87 (and it
// reports a probability of 0 as the lowest float). Such a value is not a measurement.
// Its running sum is f32 too (greedy_ids sums in f64); the reference carries the same rounding.
export const MIN_LOGPROB = -80;

/** The first index where two id lists differ, or -1 when they are equal. */
export function firstDivergence(a, b) {
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i;
  return -1;
}

const measured = (lp) => Number.isFinite(lp) && lp > MIN_LOGPROB;

/** Per step, the CANDIDATES most likely tokens of the base run with a measured log-prob. */
export function candidatesOf(steps) {
  return steps.map((s) => s.top.filter((t) => measured(t.logprob)).slice(0, CANDIDATES));
}

/** `(step, id) -> logprob | undefined` over llama.cpp steps. */
export function stepLookup(steps) {
  const maps = steps.map((s) => new Map(s.top.map((t) => [t.id, t.logprob])));
  return (step, id) => maps[step]?.get(id);
}

/** The same over greedy_ids' `forced`, whose `logprobs` are in the candidates' order. */
export function forcedLookup(forced, candidates) {
  const maps = forced.map((f, i) => new Map([...candidates[i].map((c, j) => [c.id, f.logprobs[j]]), [f.argmax, f.argmax_logprob]]));
  return (step, id) => maps[step]?.get(id);
}

/**
 * |log-prob difference| of `lookup` against the base run's candidates: max, mean, where the
 * max is, how many were compared, and how many `lookup` had no measured value for.
 */
export function logprobDiff(candidates, lookup) {
  const d = { max: 0, mean: 0, compared: 0, missing: 0, maxStep: -1, maxId: -1 };
  let sum = 0;
  candidates.forEach((step, i) => {
    for (const { id, logprob } of step) {
      const other = lookup(i, id);
      if (!measured(other)) {
        d.missing++;
        continue;
      }
      const diff = Math.abs(other - logprob);
      sum += diff;
      d.compared++;
      if (diff > d.max) Object.assign(d, { max: diff, maxStep: i, maxId: id });
    }
  });
  d.mean = d.compared ? sum / d.compared : 0;
  return d;
}

/** How far `lookup` puts token `a` above token `b` at `step`; null when either is not measured. */
export function margin(lookup, step, a, b) {
  const [x, y] = [lookup(step, a), lookup(step, b)];
  return measured(x) && measured(y) ? x - y : null;
}

/** The candidates of each step, and bfi's own choice there when llama.cpp lists it at all. */
function judgedIds(asked, bfi, base) {
  return asked.map((step, i) => {
    const ids = step.map((t) => t.id);
    const { argmax } = bfi.forced[i];
    return ids.includes(argmax) || base(i, argmax) === undefined ? ids : [...ids, argmax];
  });
}

/** Per step, the mean error of `lookup` over its candidates. */
const stepErrors = (exact, lookup) => exact.map((step, i) => logprobDiff([step], (_, id) => lookup(i, id)).mean);

/** The candidates `ids` with the reference's log-prob, those it has a measured one for. */
const withExact = (ids, ref) => ids.map((step, i) => step.map((id) => ({ id, logprob: ref(i, id) })).filter((t) => measured(t.logprob)));

/** What one run's errors are, and what they are held to: its mean and its per-step errors. */
const errorsOf = (exact, lookup) => ({ mean: logprobDiff(exact, lookup).mean, steps: stepErrors(exact, lookup) });

/** `runs` (`errorsOf`) without those that repeat an earlier one bit for bit. */
const distinct = (runs) => runs.filter((r, i) => runs.findIndex((q) => q.mean === r.mean && q.steps.every((e, at) => e === r.steps[at])) === i);

/** The largest error at step `at`, never below the largest whole-run mean. */
const worstAt = (runs, at) => Math.max(...runs.map((r) => Math.max(r.mean, r.steps[at])));

/**
 * The errors a limit is a multiple of, from the `errorsOf` of the runs that set it. A run counts
 * at a step up to STEP_SUPPORT x the others; a repeat of a run does not vouch for it.
 */
const scaleOf = (all) => {
  const runs = distinct(all);
  const supported = (r, at) => (runs.length === 1 ? r.steps[at] : Math.min(r.steps[at], STEP_SUPPORT * worstAt(runs.filter((q) => q !== r), at)));
  const mean = Math.max(...runs.map((r) => r.mean));
  return { mean, steps: runs[0].steps.map((_, at) => Math.max(mean, ...runs.map((r) => supported(r, at)))) };
};

/**
 * Each distinct llama.cpp run judged as bfi is, against its other runs: `{ run, mean, steps }`,
 * its errors over what the limits are multiples of. What ERROR_FACTORS are read off
 * (parity-calibrate.mjs); bfi has no part in it.
 */
export function selfRatios({ llama, controls, reference }) {
  const exact = withExact(candidatesOf(llama.steps).map((s) => s.map((t) => t.id)), stepLookup(reference.steps));
  const runs = distinct([{ name: 'plain', steps: llama.steps }, ...controls].map(({ name, steps }) => ({ run: name, ...errorsOf(exact, stepLookup(steps)) })));
  if (runs.length < 2) return [];
  return runs.map((r) => {
    const scale = scaleOf(runs.filter((q) => q !== r));
    return { run: r.run, mean: r.mean / scale.mean, steps: r.steps.map((e, at) => e / scale.steps[at]) };
  });
}

/**
 * Every number the verdict and the report read. `llama.steps` is the plain run, `bfi.forced`
 * greedy_ids' teacher-forced pass over its ids, `controls` `[{ name, steps }]` and `reference`
 * `{ type, steps }` over the same ids. `steps` has bfi's error at every step, its limit, and its
 * ratio to llama.cpp's (what the step factors are compared with). A disagreement is a step where bfi's teacher-forced argmax is not llama.cpp's token; its
 * `margins` say, per run, how far that run puts llama.cpp's token above bfi's (negative: it
 * prefers bfi's; null: not measured).
 */
export function closeness(llama, bfi, controls, reference) {
  const asked = candidatesOf(llama.steps);
  const [base, own, ref] = [stepLookup(llama.steps), forcedLookup(bfi.forced, asked), stepLookup(reference.steps)];
  const ids = judgedIds(asked, bfi, base);
  const exact = withExact(ids, ref);
  const listed = withExact(asked.map((step) => step.map((t) => t.id)), ref);
  const count = (steps) => steps.reduce((n, s) => n + s.length, 0);
  const runs = [{ name: 'llama.cpp', lookup: base }, ...controls.map((c) => ({ name: `llama.cpp ${c.name}`, lookup: stepLookup(c.steps) }))];
  const errors = runs.map(({ name, lookup }) => ({ name, exercised: lookup === base || logprobDiff(asked, lookup).max > 0, ...logprobDiff(exact, lookup) }));
  const scale = scaleOf(runs.map(({ lookup }) => errorsOf(exact, lookup)));
  const everyRun = [...runs, { name: 'bfi', lookup: own }, { name: 'reference', lookup: ref }];
  return {
    referenceType: reference.type,
    unreferenced: count(asked) - count(listed),
    incomplete: runs.filter(({ lookup }) => logprobDiff(listed, lookup).missing > 0).map((r) => r.name),
    bfi: logprobDiff(exact, own),
    llama: errors,
    worstMean: scale.mean,
    meanLimit: ERROR_FACTORS.mean * scale.mean,
    steps: stepErrors(exact, own).map((error, at) => ({ at, error, limit: ERROR_FACTORS.step * scale.steps[at], ratio: error / scale.steps[at] })),
    disagreements: bfi.forced.flatMap(({ argmax }, at) => {
      const theirs = llama.generated[at];
      if (argmax === theirs) return [];
      return [{ at, llama: theirs, bfi: argmax, margins: everyRun.map(({ name, lookup }) => ({ name, margin: margin(lookup, at, theirs, argmax) })) }];
    }),
  };
}

/**
 * Why nothing can be judged by these runs, or null. `c` is their closeness. A fault here is in
 * llama.cpp's runs or the harness, never in bfi.
 */
export function runsFault(llama, controls, reference, c) {
  for (const { name, steps } of [...controls, { name: 'reference', steps: reference.steps }]) {
    if (steps.length !== llama.generated.length) return `${name} has ${steps.length} steps, the plain run ${llama.generated.length}`;
    const at = steps.findIndex((s, i) => s.id !== llama.generated[i]);
    if (at !== -1) return `${name} was fed ${steps[at].id} at step ${at}, the plain run ${llama.generated[at]}`;
  }
  if (c.unreferenced > 0) return `the reference gave no usable log-prob for ${c.unreferenced} of llama.cpp's candidates`;
  if (c.incomplete.length) return `no usable log-prob for some of llama.cpp's candidates in: ${c.incomplete.join(', ')}`;
  const [plain, ...others] = c.llama;
  if (!(plain.mean > 0)) return 'llama.cpp has no error against the reference: it ran the same weights, or none';
  if (!(c.worstMean <= MAX_REFERENCE_DISTANCE)) return `llama.cpp's mean error against the reference is ${fmt(c.worstMean)} > ${MAX_REFERENCE_DISTANCE}: it is not the same model`;
  const off = others.find((e) => !(e.mean <= MAX_CONTROL_SPREAD * plain.mean));
  if (off) return `${off.name}'s mean error ${fmt(off.mean)} > ${MAX_CONTROL_SPREAD} x the plain run's ${fmt(plain.mean)}: that control is broken`;
  for (const { run, mean, steps } of selfRatios({ llama, controls, reference })) {
    if (!(mean <= MAX_CONTROL_SPREAD)) return `llama.cpp's ${run} run has a mean error ${mean.toFixed(2)} x that of its other runs (at most ${MAX_CONTROL_SPREAD} x): it is broken`;
    const at = steps.findIndex((ratio) => !(ratio <= ERROR_FACTORS.step));
    if (at !== -1) return `llama.cpp's ${run} run is ${steps[at].toFixed(2)} x as far off as its other runs at step ${at} (at most ${ERROR_FACTORS.step} x, as for bfi): it is broken there`;
  }
  return null;
}

/** `{ verdict, reasons }`: the rule in this file's header. `c` is null when nothing was measured. */
export function judge(divergesAt, c) {
  const same = divergesAt === -1;
  if (!c) return { verdict: 'unmeasured', reasons: ['log-probabilities were not measured'] };
  const reasons = [];
  if (c.bfi.compared === 0 || c.bfi.missing > 0) reasons.push(`bfi gave no usable log-prob for ${c.bfi.missing} candidates`);
  for (const { at, llama, bfi, margins } of c.disagreements) {
    const marginOf = (run) => margins.find((m) => m.name === run).margin;
    const unmeasured = ['llama.cpp', 'bfi', 'reference'].filter((run) => marginOf(run) === null);
    if (marginOf('reference') > MAX_FLIP_MARGIN) reasons.push(`at token ${at} bfi picks ${bfi}, which the reference puts ${fmt(marginOf('reference'))} below llama.cpp's ${llama} (at most ${MAX_FLIP_MARGIN})`);
    if (unmeasured.length) reasons.push(`at token ${at} bfi's choice ${bfi} could not be measured in: ${unmeasured.join(', ')} (llama.cpp lists its top ${N_PROBS})`);
  }
  if (!(c.bfi.mean <= c.meanLimit)) reasons.push(`bfi's mean error ${fmt(c.bfi.mean)} > ${ERROR_FACTORS.mean} x llama.cpp's ${fmt(c.worstMean)}`);
  for (const { at, error, limit } of c.steps) {
    if (!(error <= limit)) reasons.push(`bfi's error at step ${at} ${fmt(error)} > ${ERROR_FACTORS.step} x llama.cpp's ${fmt(limit / ERROR_FACTORS.step)}`);
  }
  const [pass, fail] = same ? ['identical', 'drift'] : ['within-noise', 'different'];
  return { verdict: reasons.length ? fail : pass, reasons };
}

/** The steps where bfi is further off than ERROR_FACTORS.stepWarning allows, failing or not. */
export const stepWarnings = (c) => c.steps.filter(({ ratio }) => ratio > ERROR_FACTORS.stepWarning);

/**
 * One judged result without its log-probs: what parity-calibrate.mjs needs of llama.cpp (`self`,
 * its own ratios, over `n` steps), and bfi's ratios apart from them.
 */
export function ratiosOf(r) {
  const { bfi, worstMean, steps } = r.closeness;
  return { name: r.name, n: steps.length, self: selfRatios(r), bfi: { mean: bfi.mean / worstMean, steps: steps.map((s) => s.ratio) } };
}

/** A report number: 4 decimals, or 2 significant digits when it would round to zero. */
export function fmt(x) {
  if (x === null || x === undefined) return '-';
  return x !== 0 && Math.abs(x) < 0.001 ? x.toExponential(1) : x.toFixed(4);
}
