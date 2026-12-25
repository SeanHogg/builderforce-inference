// Where the ERROR_FACTORS of bench/parity-verdict.mjs come from, and what they catch
// (COM-G042). Reads the ratios.json (or results.json) of arch-parity runs, the artifact
// parity-ratios of every CI run: the more CPUs among them the better.
//
// Without --detect it uses llama.cpp's numbers only: each of its runs judged against its other
// runs (selfRatios), the tail of those ratios, and per limit how many failures of a correct
// engine that predicts for one CI run. With --detect it adds errors to bfi's log-probs until
// the verdict fails, and prints the smallest size that always does; that needs results.json.
//
// Run: node bench/parity-calibrate.mjs [--detect] <ratios.json> [<ratios.json> ...]
import { readFileSync } from 'node:fs';

import { compareRun } from './arch-parity.mjs';
import { ERROR_FACTORS, selfRatios } from './parity-verdict.mjs';

/**
 * P(ratio > limit) from the largest 5% of `sample` (at least 10) by a power-law tail (Hill's
 * estimator). Rounding noise falls off faster than a power law, so this errs on the high side.
 */
export function tailProbability(sample, limit) {
  const sorted = [...sample].sort((a, b) => b - a);
  const k = Math.max(10, Math.ceil(sorted.length * 0.05));
  if (sorted.length <= k) throw new Error(`${sorted.length} ratios are too few for a tail`);
  const from = sorted[k];
  if (limit <= from) return sorted.filter((x) => x > limit).length / sorted.length;
  const spread = sorted.slice(0, k).reduce((sum, x) => sum + Math.log(x / from), 0) / k;
  return spread === 0 ? 0 : (k / sorted.length) * (limit / from) ** (-1 / spread);
}

/** The self ratios of many results or `ratiosOf` them, runs that repeat another's (the same CPU) left out. */
export function pooledRatios(results) {
  const seen = new Set();
  const pool = { mean: [], step: [] };
  for (const r of results) {
    for (const { run, mean, steps } of r.self ?? selfRatios(r)) {
      const key = JSON.stringify([r.name, run, mean, steps]);
      if (seen.has(key)) continue;
      seen.add(key);
      pool.mean.push(mean);
      pool.step.push(...steps);
    }
  }
  return pool;
}

/** `bfi` with `add(step)` nats added to every log-prob of a step. */
const shifted = (bfi, add) => ({
  ...bfi,
  forced: bfi.forced.map((f, i) => ({ ...f, argmax_logprob: f.argmax_logprob + add(i), logprobs: f.logprobs.map((x) => x + add(i)) })),
});

/** The smallest size, in nats, at which `add(step, size)` fails the verdict with either sign. */
export function detectable(r, add) {
  const fails = (size) => compareRun(r.name, r.llama, shifted(r.bfi, (i) => add(i, size)), r.controls, r.reference).reasons.length > 0;
  let [low, high] = [0, 64];
  for (let i = 0; i < 14; i++) {
    const size = (low + high) / 2;
    if (fails(size) && fails(-size)) high = size;
    else low = size;
  }
  return high;
}

function printFactors(files) {
  const pool = pooledRatios(files.flat());
  const [results] = files;
  const tests = { mean: results.length, step: results.reduce((n, r) => n + (r.n ?? r.llama.steps.length), 0) };
  for (const [kind, limits] of Object.entries({ mean: [1.25, 1.5, 1.75, 2, 2.5], step: [2, 3, 4, 5, 6, 7, 8] })) {
    const sample = pool[kind].sort((a, b) => b - a);
    console.log(`${kind}: ${sample.length} llama.cpp ratios, largest ${sample.slice(0, 6).map((x) => x.toFixed(2)).join(' ')}; ${tests[kind]} tests per CI run`);
    for (const limit of limits) console.log(`  limit ${limit}: ${(tests[kind] * tailProbability(sample, limit)).toFixed(4)} false failures per CI run, ${sample.filter((x) => x > limit).length} in the sample`);
  }
}

function printDetection(results) {
  const of = Map.groupBy(results, (r) => r.name);
  console.log(`\nSmallest error found, in nats, at factors ${JSON.stringify(ERROR_FACTORS)}\n\n| model/prompt | one step: easiest | median | hardest | every step |\n|---|---|---|---|---|`);
  for (const [name, runs] of of) {
    const one = runs.flatMap((r) => r.llama.steps.map((_, at) => detectable(r, (i, size) => (i === at ? size : 0)))).sort((a, b) => a - b);
    const all = runs.map((r) => detectable(r, (_, size) => size));
    console.log(`| ${name} | ${[one[0], one[one.length >> 1], one.at(-1), Math.max(...all)].map((x) => x.toFixed(2)).join(' | ')} |`);
  }
}

if (process.argv[1]?.endsWith('parity-calibrate.mjs')) {
  const args = process.argv.slice(2);
  const runs = args.filter((a) => a !== '--detect').map((f) => JSON.parse(readFileSync(f, 'utf8')));
  const files = runs.map((r) => r.ratios ?? r.results.filter((x) => !x.error));
  if (!files.length) throw new Error('usage: parity-calibrate.mjs [--detect] <ratios.json> ...');
  console.log(`CPUs: ${[...new Set(runs.map((r) => r.meta.cpu ?? 'not recorded'))].join(', ')}`);
  printFactors(files);
  if (args.includes('--detect')) printDetection(runs.flatMap((r) => (r.results ?? []).filter((x) => !x.error)));
}
