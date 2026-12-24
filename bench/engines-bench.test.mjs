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
