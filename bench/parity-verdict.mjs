// How close bfi's log-probabilities are to llama.cpp's, and what a differing greedy id means
// (bench/arch-parity.mjs, COM-G042). Pure functions: no process, no file, no network.
//
// A step is `{ id, top: [{ id, logprob }] }`: the id fed next and llama.cpp's most likely
// tokens before it, best first. Every engine is read on the SAME ids (teacher forcing), so
// step i always compares the same context.
//
// The verdict rule (judge):
//   identical  the greedy ids are the same.
//   near-tie   they differ, and ALL of these are <= the tolerance:
//                - llama.cpp's margin between the two competing tokens at the first divergence,
//                - bfi's margin between them there,
//                - the largest |log-prob difference| bfi vs llama.cpp over every step.
//              tolerance = TOLERANCE_FACTOR x the largest |log-prob difference| llama.cpp shows
//              against ITSELF on that model, over the same steps and tokens (CONTROLS).
//   different  anything else, missing numbers included.
// The tolerance is measured per model and per run. No control difference means tolerance 0.

/** llama.cpp configurations that compute the same function by other kernels or another graph. */
export const CONTROLS = [
  { name: 'no-repack', args: ['--no-repack'], why: 'weights stay in GGUF row order: the plain dot kernels, not the interleaved ones' },
  { name: 'fa-off', args: ['-fa', 'off'], why: 'separate K·Q, softmax and V products in place of the fused flash-attention op' },
  { name: 'kv-f32', args: ['-ctk', 'f32', '-ctv', 'f32'], why: 'KV cache in f32 (as bfi keeps it) in place of f16' },
];

// Each control changes ONE group of kernels and keeps the rest bit for bit. bfi has its own
// code for all three groups at once: the weight matmuls, attention (with its cache), and the
// norm / activation / RoPE arithmetic. Three independent errors, each at most the size the
// controls show, add up to sqrt(3) = 1.73 of it; rounded up to 2. It is not fitted to a run.
export const TOLERANCE_FACTOR = 2;

/** Tokens asked of llama.cpp per step: enough to find the other engine's choice among them. */
export const N_PROBS = 64;
/** The most likely tokens of each step whose log-probs are compared. */
export const CANDIDATES = 10;
// llama-server takes the softmax in f32, where exp() leaves the normal range near -87 (and it
// reports a probability of 0 as the lowest float). Such a value is not a measurement.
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
 * Every number the verdict and the report read. `llama.steps` is the base run, `bfi.forced`
 * greedy_ids' teacher-forced pass over its ids, `controls` `[{ name, steps }]` over the same ids.
 */
export function closeness(llama, bfi, controls) {
  const candidates = candidatesOf(llama.steps);
  const [base, own] = [stepLookup(llama.steps), forcedLookup(bfi.forced, candidates)];
  const self = controls.map((c) => ({ name: c.name, ...logprobDiff(candidates, stepLookup(c.steps)) }));
  const selfMax = Math.max(0, ...self.map((c) => c.max));
  const at = firstDivergence(llama.generated, bfi.generated);
  const pair = at === -1 ? null : { llama: llama.generated[at], bfi: bfi.generated[at] };
  return {
    bfi: logprobDiff(candidates, own),
    controls: self,
    selfMax,
    tolerance: TOLERANCE_FACTOR * selfMax,
    competing: pair && {
      ...pair,
      // each engine's preference for its own token, so both are >= 0
      llamaMargin: margin(base, at, pair.llama, pair.bfi),
      bfiMargin: margin(own, at, pair.bfi, pair.llama),
    },
  };
}

/** `{ verdict, reasons }`: the rule in this file's header. `c` is null when nothing was measured. */
export function judge(divergesAt, c) {
  if (divergesAt === -1) return { verdict: 'identical', reasons: [] };
  if (!c) return { verdict: 'different', reasons: ['log-probabilities were not measured'] };
  const reasons = [];
  const within = (what, value) => {
    if (value === null) reasons.push(`${what} could not be measured (a token is outside llama.cpp's top ${N_PROBS})`);
    else if (!(value <= c.tolerance)) reasons.push(`${what} ${fmt(value)} > tolerance ${fmt(c.tolerance)}`);
  };
  if (!c.controls.some((k) => k.compared > 0)) reasons.push('no control run to derive a tolerance from');
  if (c.bfi.compared === 0 || c.bfi.missing > 0) reasons.push(`bfi gave no usable log-prob for ${c.bfi.missing} candidates`);
  within("llama.cpp's margin", c.competing.llamaMargin);
  within("bfi's margin", c.competing.bfiMargin);
  within('max |log-prob difference|', c.bfi.max);
  return { verdict: reasons.length ? 'different' : 'near-tie', reasons };
}

/** A report number: 4 decimals, or 2 significant digits when it would round to zero. */
export function fmt(x) {
  if (x === null || x === undefined) return '-';
  return x !== 0 && Math.abs(x) < 0.001 ? x.toExponential(1) : x.toFixed(4);
}
