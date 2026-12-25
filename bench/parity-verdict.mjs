// How close bfi's log-probabilities are to llama.cpp's, and what a differing greedy id means
// (bench/arch-parity.mjs, COM-G042). Pure functions: no process, no file, no network.
//
// A step is `{ id, top: [{ id, logprob }] }`: the id fed next and llama.cpp's most likely
// tokens before it, best first. Every engine is read on the SAME ids (teacher forcing), so
// step i always compares the same context.
//
// The verdict rule (judge). The numbers it reads:
//   max, mean   |log-prob difference| bfi vs llama.cpp over every step's candidates;
//   margins     at EVERY step where bfi's teacher-forced argmax is not llama.cpp's token: how far
//               llama.cpp puts its own token above bfi's, and bfi its own above llama.cpp's.
// max and the margins are held to TOLERANCE_FACTOR x the largest max llama.cpp shows against
// ITSELF on that model, over the same steps and tokens (CONTROLS); mean to TOLERANCE_FACTOR x
// the largest mean, so one outlier in a control does not excuse a difference everywhere.
//   identical  the greedy ids are the same and max and mean are within tolerance.
//   drift      the ids are the same, but the log-probs are outside tolerance: an error that
//              keeps the order of the tokens (a missing final soft cap) shows only here.
//   near-tie   the ids differ, and max, mean and all margins are within tolerance.
//   different  anything else, missing numbers included.
// The tolerance is measured per model and per run. A control whose max is exactly 0 changed
// nothing and is 'not exercised'. The tolerance is sound only if an exercised control changes
// the weight matmuls, the bulk of what bfi computes by its own code. Without one it is too
// small to condemn a run by: a drift then warns and does not fail. The other verdicts stand.

/**
 * llama.cpp configurations that compute the same function by other kernels or another graph.
 * `matmul`: the control replaces weight matmul kernels (when it changes anything at all).
 * `cpuVariant`: run on the release with only that ggml-cpu library (parity-llama.mjs).
 */
export const CONTROLS = [
  { name: 'no-repack', matmul: true, args: ['--no-repack'], why: 'weights stay in GGUF row order: the plain dot kernels, not the interleaved ones; no change for Q8_0 on AVX2 or AVX-512, where it is never interleaved' },
  {
    name: 'cpu-piledriver',
    matmul: true,
    cpuVariant: 'piledriver',
    args: ['--no-repack'],
    // Any runner with AVX2 can run it; its flags are haswell's without AVX2 and BMI2.
    why: 'the AVX build of every CPU kernel: its quantized dot products multiply, then add (two roundings; the AVX2 ones fuse them) and for Q8_0 sum the blocks in pairs, half a vector each',
  },
  { name: 'fa-off', matmul: false, args: ['-fa', 'off'], why: 'separate K·Q, softmax and V products in place of the fused flash-attention op' },
  { name: 'kv-f32', matmul: false, args: ['-ctk', 'f32', '-ctv', 'f32'], why: 'KV cache in f32 (as bfi keeps it) in place of f16' },
];

// A control replaces part of llama.cpp's arithmetic; bfi replaces all of it (weight matmuls,
// attention and its cache, norms, activations, RoPE), so it may differ by more than any one
// control does. 2 is the allowance for that: a judgement, not a bound derived from the
// controls (nothing shows their errors are independent or cover every group), and not fitted
// to a run.
export const TOLERANCE_FACTOR = 2;

/** Tokens asked of llama.cpp per step: enough to find the other engine's choice among them. */
export const N_PROBS = 64;
/** The most likely tokens of each step whose log-probs are compared. */
export const CANDIDATES = 10;
// llama-server takes the softmax in f32, where exp() leaves the normal range near -87 (and it
// reports a probability of 0 as the lowest float). Such a value is not a measurement.
// Its f32 running sum over the vocabulary (greedy_ids sums in f64) also shifts a whole step's
// log-probs by a rounding error that no control shows: it is part of bfi's difference.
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

/**
 * Every step where bfi's teacher-forced argmax is not llama.cpp's token, with each engine's
 * preference for its own token there (null when the other's is not among its measured ones).
 */
function disagreementsOf(llama, bfi, base, own) {
  return bfi.forced.flatMap(({ argmax }, at) => {
    const theirs = llama.generated[at];
    if (argmax === theirs) return [];
    return [{ at, llama: theirs, bfi: argmax, llamaMargin: margin(base, at, theirs, argmax), bfiMargin: margin(own, at, argmax, theirs) }];
  });
}

/**
 * Every number the verdict and the report read. `llama.steps` is the base run, `bfi.forced`
 * greedy_ids' teacher-forced pass over its ids, `controls` `[{ name, matmul, steps }]` over the
 * same ids, or `{ name, matmul, error }` for one that could not run.
 */
export function closeness(llama, bfi, controls) {
  const candidates = candidatesOf(llama.steps);
  const [base, own] = [stepLookup(llama.steps), forcedLookup(bfi.forced, candidates)];
  const self = controls.map(({ name, matmul = false, steps, error }) => {
    const d = steps ? logprobDiff(candidates, stepLookup(steps)) : { max: 0, mean: 0, compared: 0, missing: 0, error };
    return { name, matmul, exercised: d.max > 0, ...d };
  });
  const [selfMax, selfMean] = ['max', 'mean'].map((k) => Math.max(0, ...self.map((c) => c[k])));
  const disagreements = disagreementsOf(llama, bfi, base, own);
  return {
    bfi: logprobDiff(candidates, own),
    controls: self,
    selfMax,
    selfMean,
    tolerance: TOLERANCE_FACTOR * selfMax,
    meanTolerance: TOLERANCE_FACTOR * selfMean,
    sound: self.some((c) => c.matmul && c.exercised),
    disagreements,
    competing: disagreements[0] ?? null, // the first one is where the greedy ids part
  };
}

/** `{ verdict, reasons }`: the rule in this file's header. `c` is null when nothing was measured. */
export function judge(divergesAt, c) {
  const same = divergesAt === -1;
  if (!c) return same ? { verdict: 'identical', reasons: [] } : { verdict: 'different', reasons: ['log-probabilities were not measured'] };
  const reasons = [];
  const within = (what, value, tolerance = c.tolerance) => {
    if (value === null) reasons.push(`${what} could not be measured (a token is outside llama.cpp's top ${N_PROBS})`);
    else if (!(value <= tolerance)) reasons.push(`${what} ${fmt(value)} > tolerance ${fmt(tolerance)}`);
    else return true;
    return false;
  };
  if (!c.controls.some((k) => k.compared > 0)) reasons.push('no control run to derive a tolerance from');
  if (c.bfi.compared === 0 || c.bfi.missing > 0) reasons.push(`bfi gave no usable log-prob for ${c.bfi.missing} candidates`);
  for (const d of c.disagreements) {
    within(`at token ${d.at} llama.cpp's margin`, d.llamaMargin);
    within(`at token ${d.at} bfi's margin`, d.bfiMargin);
  }
  // a max outside its tolerance already decides; the mean is for a max that an outlier excuses
  if (within('max |log-prob difference|', c.bfi.max)) within('mean |log-prob difference|', c.bfi.mean, c.meanTolerance);
  const [pass, fail] = same ? ['identical', 'drift'] : ['near-tie', 'different'];
  return { verdict: reasons.length ? fail : pass, reasons };
}

/** A report number: 4 decimals, or 2 significant digits when it would round to zero. */
export function fmt(x) {
  if (x === null || x === undefined) return '-';
  return x !== 0 && Math.abs(x) < 0.001 ? x.toExponential(1) : x.toFixed(4);
}
