// Where the ERROR_FACTORS of bench/parity-verdict.mjs come from, and what they catch
// (COM-G042). Reads the ratios.json (or results.json) of arch-parity runs, one per CI job in
// its artifact <job>-ratios: the more CPUs among them the better.
//
// Without --detect it uses llama.cpp's numbers only: each of its runs judged against its other
// runs (selfRatios), the tail of those ratios, and per limit how many failures of a correct
// engine that predicts for one measurement (a CPU type or a change of code not run before); then
// what STEP_SUPPORT and MAX_FLIP_MARGIN are read off. With --detect it adds errors to bfi's
// log-probs until the verdict fails, and prints the smallest size that always does; that needs
// results.json.
//
// Run: node bench/parity-calibrate.mjs [--detect] <ratios.json> [<ratios.json> ...]
import { readFileSync } from 'node:fs';

import { ERROR_FACTORS, MAX_FLIP_MARGIN, STEP_SUPPORT, closeness, selfFlips, selfRatios } from './parity-verdict.mjs';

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
  const pool = { mean: [], step: [], candidate: [], flips: [] };
  const isNew = (...parts) => {
    const key = JSON.stringify(parts);
    return !seen.has(key) && seen.add(key);
  };
  for (const r of results) {
    for (const { run, mean, max, steps } of r.self ?? selfRatios(r)) {
      if (!isNew(r.name, run, mean, steps)) continue;
      pool.mean.push(mean);
      pool.step.push(...steps);
      if (max !== undefined) pool.candidate.push(max); // absent from the files of older runs
    }
    const flips = r.self ? r.flips ?? [] : selfFlips(r);
    if (isNew(r.name, flips)) pool.flips.push(...flips);
  }
  return pool;
}

/** The smallest size, in nats, at which bfi's log-probs plus `add(step, size)` are over a limit with either sign. */
export function detectable(r, add, c = closeness(r.llama, r.bfi, r.controls, r.reference)) {
  const fails = (size) => {
    const sums = c.steps.map(({ signed }, at) => signed.reduce((sum, e) => sum + Math.abs(e + add(at, size)), 0));
    const compared = c.steps.reduce((n, { signed }) => n + signed.length, 0);
    const overAt = ({ signed, limit, candidateLimit }, at) => sums[at] / signed.length > limit || signed.some((e) => Math.abs(e + add(at, size)) > candidateLimit);
    return sums.reduce((a, b) => a + b, 0) / compared > c.meanLimit || c.steps.some(overAt);
  };
  let [low, high] = [0, 64];
  for (let i = 0; i < 20; i++) {
    const size = (low + high) / 2;
    if (fails(size) && fails(-size)) high = size;
    else low = size;
  }
  return high;
}

/** A Markdown table of what `results` could have caught, a row per `keyOf(result)`. */
export function detectionTable(results, keyOf = (r) => r.name) {
  const rows = [...Map.groupBy(results, keyOf)].map(([name, runs]) => {
    const one = runs.flatMap((r) => {
      const c = closeness(r.llama, r.bfi, r.controls, r.reference);
      return c.steps.map((_, at) => detectable(r, (i, size) => (i === at ? size : 0), c));
    });
    one.sort((a, b) => a - b);
    const all = runs.map((r) => detectable(r, (_, size) => size));
    return `| ${name} | ${[one[0], one[one.length >> 1], one.at(-1), Math.max(...all)].map((x) => x.toFixed(2)).join(' | ')} |`;
  });
  return [
    'Smallest error of bfi that fails, in nats, added to all of a step\'s log-probs:',
    '',
    '| | one step: easiest | median | hardest | every step |',
    '|---|---|---|---|---|',
    ...rows,
  ].join('\n');
}

/** What the two limits that are no ERROR_FACTORS rest on, a line each. */
export function supportLines({ step, flips }) {
  const above = step.filter((x) => x > STEP_SUPPORT).length;
  const largest = [...flips].sort((a, b) => b - a).slice(0, 5).map((x) => x.toFixed(2));
  return [
    `STEP_SUPPORT ${STEP_SUPPORT}: ${above} of ${step.length} step ratios are above it (${((100 * above) / step.length).toFixed(1)}%)`,
    `MAX_FLIP_MARGIN ${MAX_FLIP_MARGIN}: ${flips.length} choices of a control differ from the plain run's, overturning at most ${largest.join(' ') || '-'} nats`,
  ];
}

function printFactors(files) {
  const pool = pooledRatios(files.flat());
  const results = [...new Map(files.flat().map((r) => [r.name, r])).values()]; // a run's rows are spread over its jobs
  const tests = { mean: results.length, candidate: results.length, step: results.reduce((n, r) => n + (r.n ?? r.llama.steps.length), 0) };
  for (const [kind, limits] of Object.entries({ mean: [1.25, 1.5, 1.75, 2, 2.5], step: [2, 3, 4, 5, 6, 7, 8], candidate: [2, 2.5, 3, 3.5, 4] })) {
    if (!pool[kind].length) continue;
    const sample = pool[kind].sort((a, b) => b - a);
    console.log(`${kind}: ${sample.length} llama.cpp ratios, largest ${sample.slice(0, 6).map((x) => x.toFixed(2)).join(' ')}; ${tests[kind]} tests per run`);
    for (const limit of limits) console.log(`  limit ${limit}: ${(tests[kind] * tailProbability(sample, limit)).toFixed(4)} false failures per new CPU or code change, ${sample.filter((x) => x > limit).length} in the sample`);
  }
  console.log(supportLines(pool).join('\n'));
}

if (process.argv[1]?.endsWith('parity-calibrate.mjs')) {
  const args = process.argv.slice(2);
  const runs = args.filter((a) => a !== '--detect').map((f) => JSON.parse(readFileSync(f, 'utf8')));
  const files = runs.map((r) => r.ratios ?? r.results.filter((x) => !x.error));
  if (!files.length) throw new Error('usage: parity-calibrate.mjs [--detect] <ratios.json> ...');
  console.log(`CPUs: ${[...new Set(runs.map((r) => r.meta.cpu ?? 'not recorded'))].join(', ')}`);
  printFactors(files);
  if (args.includes('--detect')) console.log(`\nAt factors ${JSON.stringify(ERROR_FACTORS)}. ${detectionTable(runs.flatMap((r) => (r.results ?? []).filter((x) => !x.error)))}`);
}
