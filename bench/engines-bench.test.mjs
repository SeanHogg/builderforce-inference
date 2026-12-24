// node --test bench/engines-bench.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { median, stats, verdict, parseBenchOutput, parseArgs, buildReport } from './engines-bench.mjs';

test('median handles odd and even counts', () => {
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([4, 1, 3, 2]), 2.5);
});

test('stats reports median, min, max and cv', () => {
  const s = stats([10, 12, 11, 13, 9]);
  assert.equal(s.median, 11);
  assert.equal(s.min, 9);
  assert.equal(s.max, 13);
  assert.ok(Math.abs(s.cv_pct - 100 * (Math.sqrt(2.5) / 11)) < 1e-9);
});

test('verdict uses non-overlapping min/max as the bar', () => {
  const lo = stats([10, 11, 12]);
  const hi = stats([20, 21, 22]);
  const mid = stats([11.5, 20.5, 21]);
  assert.equal(verdict(hi, lo), 'faster');
  assert.equal(verdict(lo, hi), 'slower');
  assert.equal(verdict(mid, hi), 'within spread');
  assert.equal(verdict(stats([]), hi), 'not run');
});

test('parseBenchOutput reads bfi and llama-bench tables', () => {
  assert.deepEqual(parseBenchOutput('| m | 1 MiB | cpu | pp512 | 17.78 |\n| m | 1 MiB | cpu | tg128 | 9.54 |'), { pp: 17.78, tg: 9.54 });
  assert.deepEqual(parseBenchOutput('| q | 1 MiB | 1 B | CPU | 8 | pp512 | 197.05 ± 0.00 |\n| q | 1 MiB | 1 B | CPU | 8 | tg128 | 21.27 ± 0.00 |'), { pp: 197.05, tg: 21.27 });
  assert.deepEqual(parseBenchOutput('nothing'), { pp: null, tg: null });
});

test('parseArgs collects repeated options', () => {
  const o = parseArgs(['--engine', 'a=1', '--engine', 'b=2', '--threads', '4', '--rounds', '3', '--pair', 'a:b']);
  assert.deepEqual(o.engine, ['a=1', 'b=2']);
  assert.equal(o.threads, 4);
  assert.equal(o.rounds, 3);
  assert.deepEqual(o.pair, ['a:b']);
  assert.throws(() => parseArgs(['--nope', 'x']));
});

test('buildReport counts failed runs and yields a verdict per pair/metric', () => {
  const samples = [
    { model: 'm', engine: 'x', pp: 100, tg: 20, failed: false, pre_load_pct: 1, flagged_loaded: false },
    { model: 'm', engine: 'x', pp: 101, tg: 21, failed: false, pre_load_pct: 2, flagged_loaded: false },
    { model: 'm', engine: 'y', pp: 50, tg: 20.5, failed: false, pre_load_pct: 1, flagged_loaded: false },
    { model: 'm', engine: 'y', pp: null, tg: null, failed: true, pre_load_pct: 1, flagged_loaded: false },
  ];
  const r = buildReport({}, ['x', 'y'], ['m'], samples, [['x', 'y']]);
  assert.equal(r.cells.m.y.failed_runs, 1);
  const byMetric = Object.fromEntries(r.verdicts.map((v) => [v.metric, v.verdict]));
  assert.equal(byMetric.pp512, 'faster');
  assert.equal(byMetric.tg128, 'within spread');
});

// regression tests for the review findings on 27bf79d
import { classifyRun, shouldRetry, roundOrder, otherBusyPct, MIN_SAMPLES } from './engines-bench.mjs';

test('regression: a bfi tg run that stopped short is parsed and fails the sample', () => {
  const out = '| m | 1 MiB | cpu | pp512 | 100.00 |\n| m | 1 MiB | cpu | tg128 | 50.00 |\nrates: ...\ntg128: generated 33 of 128 requested tokens (stopped early); its t/s is over the 32 decoded after the first';
  const parsed = parseBenchOutput(out);
  assert.equal(parsed.tg_generated, 33);
  assert.deepEqual(classifyRun(0, parsed, [0, 0, 0]), { failed: true, loaded: false, short: true });
  assert.deepEqual(classifyRun(0, parseBenchOutput('| pp512 | 1 |\n| tg128 | 2 |'), [0, 0, 0]), { failed: false, loaded: false, short: false });
});

test('regression: load sampled during the run counts, and other load excludes the run itself', () => {
  // 400 jiffies elapsed, 100 idle, 200 spent by the run: 100 by others = 25 %.
  assert.equal(otherBusyPct({ total: 0, idle: 0, child: 0 }, { total: 400, idle: 100, child: 200 }), 25);
  assert.equal(otherBusyPct({ total: 0, idle: 0, child: 50 }, { total: 400, idle: 100, child: 0 }), null, 'child gone: no reading');
  const ok = { pp: 1, tg: 2 };
  assert.equal(classifyRun(0, ok, [1, 90, 1]).loaded, true, 'a spike during the run flags it');
  assert.equal(classifyRun(0, ok, [null, null, null]).loaded, false);
});

test('regression: a run still loaded after its retries is excluded from the stats and the verdict', () => {
  const s = (engine, tg, extra = {}) => ({ model: 'm', engine, pp: tg, tg, failed: false, flagged_loaded: false, pre_load_pct: 0, ...extra });
  const samples = [s('x', 10), s('x', 11), s('x', 12), s('x', 99, { flagged_loaded: true }), s('y', 20), s('y', 21), s('y', 22)];
  const r = buildReport({}, ['x', 'y'], ['m'], samples, [['x', 'y']], { minSamples: MIN_SAMPLES });
  assert.equal(r.cells.m.x.tg128.n, 3);
  assert.equal(r.cells.m.x.tg128.max, 12);
  assert.equal(r.cells.m.x.flagged_loaded_runs, 1);
  assert.equal(r.verdicts.find((v) => v.metric === 'tg128').verdict, 'slower');
});

test('regression: fewer than MIN_SAMPLES clean samples gives "insufficient samples"', () => {
  assert.equal(MIN_SAMPLES, 3);
  assert.equal(verdict(stats([30, 31]), stats([10, 11, 12]), MIN_SAMPLES), 'insufficient samples');
  assert.equal(verdict(stats([30, 31, 32]), stats([10, 11, 12]), MIN_SAMPLES), 'faster');
  assert.equal(verdict(stats([]), stats([10, 11, 12]), MIN_SAMPLES), 'not run');
});

test('regression: round order alternates and retries stop at the attempt limits', () => {
  assert.deepEqual(roundOrder(['a', 'b', 'c'], 1), ['a', 'b', 'c']);
  assert.deepEqual(roundOrder(['a', 'b', 'c'], 2), ['c', 'b', 'a']);
  const names = ['a', 'b'];
  roundOrder(names, 2);
  assert.deepEqual(names, ['a', 'b'], 'the input is not reversed in place');
  assert.equal(shouldRetry({ failed: false, loaded: false }, 1), false);
  assert.equal(shouldRetry({ failed: false, loaded: true }, 1), true);
  assert.equal(shouldRetry({ failed: false, loaded: true }, 2), true);
  assert.equal(shouldRetry({ failed: false, loaded: true }, 3), false, 'MAX_ATTEMPTS');
  assert.equal(shouldRetry({ failed: true, loaded: false }, 1), true);
  assert.equal(shouldRetry({ failed: true, loaded: false }, 2), false, 'failed twice');
});
