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
// The verdict rule (judge). Error = |log-prob - the reference's| over every step's candidates.
//   identical     the greedy ids are the same and bfi's errors are within the limits.
//   drift         the ids are the same, but an error is over its limit: a mistake that keeps
//                 the order of the tokens (a missing final soft cap) shows only here.
//   within-noise  the ids differ, and bfi's errors are within the limits.
//   different     anything else, missing numbers included.
// The limits are ERROR_FACTORS x the largest error among llama.cpp's own runs (the plain one
// and the CONTROLS), measured per model and per run.

/**
 * llama.cpp configurations that compute the same function by other kernels or another graph:
 * more draws of its rounding noise than the plain run alone. (The type of the KV cache is not
 * one: `-ctk f32 -ctv f32` gave the plain run's log-probs bit for bit on all five models.)
 */
export const CONTROLS = [
  { name: 'no-repack', args: ['--no-repack'], why: 'weights stay in GGUF row order: the plain dot kernels, not the interleaved or AMX ones' },
  { name: 'fa-off', args: ['-fa', 'off'], why: 'separate K·Q, softmax and V products in place of the fused flash-attention op' },
];

// How much larger than llama.cpp's an error of bfi may be. Set by this argument, before any
// run was compared with a reference:
//   Both engines round the activations to the same 8-bit formats, so a correct bfi's errors are
//   another draw from llama.cpp's distribution, and the ratio of the two is 1 up to sampling.
//   mean: the 10 candidates of a step share its hidden state, so 32 steps give about 32
//     independent errors, not 320. |e| of a normal e has a standard deviation of 0.76 of its
//     mean, so a mean over 32 varies by 0.76 / sqrt(32) = 13% and the ratio of two by 19%.
//     1.5 is 2.6 of those. An extra error of bfi's own passes only up to sqrt(1.5^2 - 1) = 1.1
//     times the rounding noise that is there anyway.
//   max: one value, the most fragile step's. The largest of 32 normal draws varies by about 20%
//     and steps differ in how much they amplify, so it gets 2. It is there to catch a single
//     wrong step, which a mean hides.
export const ERROR_FACTORS = { max: 2, mean: 1.5 };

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

/**
 * Every number the verdict and the report read. `llama.steps` is the plain run, `bfi.forced`
 * greedy_ids' teacher-forced pass over its ids, `controls` `[{ name, steps }]` and `reference`
 * `{ type, steps }` over the same ids. A disagreement is a step where bfi's teacher-forced
 * argmax is not llama.cpp's token; its `margins` say, per run, how far that run puts
 * llama.cpp's token above bfi's (negative: it prefers bfi's; null: not measured).
 */
export function closeness(llama, bfi, controls, reference) {
  const asked = candidatesOf(llama.steps);
  const [base, own, ref] = [stepLookup(llama.steps), forcedLookup(bfi.forced, asked), stepLookup(reference.steps)];
  const ids = judgedIds(asked, bfi, base);
  const exact = ids.map((step, i) => step.map((id) => ({ id, logprob: ref(i, id) })).filter((t) => measured(t.logprob)));
  const count = (steps) => steps.reduce((n, s) => n + s.length, 0);
  const runs = [{ name: 'llama.cpp', lookup: base }, ...controls.map((c) => ({ name: `llama.cpp ${c.name}`, lookup: stepLookup(c.steps) }))];
  const errors = runs.map(({ name, lookup }) => ({ name, ...logprobDiff(exact, lookup) }));
  const worst = (k) => Math.max(...errors.map((e) => e[k]));
  const everyRun = [...runs, { name: 'bfi', lookup: own }, { name: 'reference', lookup: ref }];
  return {
    referenceType: reference.type,
    unreferenced: count(ids) - count(exact),
    bfi: logprobDiff(exact, own),
    llama: errors,
    worst: { max: worst('max'), mean: worst('mean') },
    limits: { max: ERROR_FACTORS.max * worst('max'), mean: ERROR_FACTORS.mean * worst('mean') },
    disagreements: bfi.forced.flatMap(({ argmax }, at) => {
      const theirs = llama.generated[at];
      if (argmax === theirs) return [];
      return [{ at, llama: theirs, bfi: argmax, margins: everyRun.map(({ name, lookup }) => ({ name, margin: margin(lookup, at, theirs, argmax) })) }];
    }),
  };
}

/** `{ verdict, reasons }`: the rule in this file's header. `c` is null when nothing was measured. */
export function judge(divergesAt, c) {
  const same = divergesAt === -1;
  if (!c) return same ? { verdict: 'identical', reasons: [] } : { verdict: 'different', reasons: ['log-probabilities were not measured'] };
  const reasons = [];
  if (c.unreferenced > 0) reasons.push(`the reference gave no usable log-prob for ${c.unreferenced} candidates`);
  if (c.bfi.compared === 0 || c.bfi.missing > 0) reasons.push(`bfi gave no usable log-prob for ${c.bfi.missing} candidates`);
  for (const { at, bfi, margins } of c.disagreements) {
    const unmeasured = ['llama.cpp', 'bfi', 'reference'].filter((run) => margins.find((m) => m.name === run).margin === null);
    if (unmeasured.length) reasons.push(`at token ${at} bfi's choice ${bfi} could not be measured in: ${unmeasured.join(', ')} (llama.cpp lists its top ${N_PROBS})`);
  }
  for (const k of ['max', 'mean']) {
    if (!(c.bfi[k] <= c.limits[k])) reasons.push(`bfi's ${k} error ${fmt(c.bfi[k])} > ${ERROR_FACTORS[k]} x llama.cpp's ${fmt(c.worst[k])}`);
  }
  const [pass, fail] = same ? ['identical', 'drift'] : ['within-noise', 'different'];
  return { verdict: reasons.length ? fail : pass, reasons };
}

/** A report number: 4 decimals, or 2 significant digits when it would round to zero. */
export function fmt(x) {
  if (x === null || x === undefined) return '-';
  return x !== 0 && Math.abs(x) < 0.001 ? x.toExponential(1) : x.toFixed(4);
}
