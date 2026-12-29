// node --test bench/engines-bench.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { median, stats, verdict, parseBenchOutput, parseArgs, buildReport } from './engines-bench.mjs';
import { classifyRun, shouldRetry, roundOrder, otherBusyPct, machineBusyPct, DEFAULT_MIN_SAMPLES, toMarkdown } from './engines-bench.mjs';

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

test('parseBenchOutput keeps the decode step lines and still reads the table', () => {
  const line = 'decode step [q8_0 1024 rows x 1088 B; 4 threads]: rows+prefetch (rows 9.1 us, rows+prefetch 7.0 us); 10 regions timed, 0.02 ms extra';
  const got = parseBenchOutput(`| m | 1 MiB | cpu | pp512 | 17.78 |\n| m | 1 MiB | cpu | tg128 | 9.54 |\n${line}\r\nother`);
  assert.deepEqual(got, { pp: 17.78, tg: 9.54, decode_steps: [line] });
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

test('regression: a bfi tg run that stopped short is parsed and flagged short, not failed', () => {
  const out = '| m | 1 MiB | cpu | pp512 | 100.00 |\n| m | 1 MiB | cpu | tg128 | 50.00 |\nrates: ...\ntg128: generated 33 of 128 requested tokens (stopped early); its t/s is over the 33 forwarded';
  const parsed = parseBenchOutput(out);
  assert.equal(parsed.tg_generated, 33);
  assert.equal(parsed.tg, 50, 'the shortfall line (current bfi wording) does not disturb the table row');
  assert.deepEqual(classifyRun(0, parsed, [0, 0, 0]), { failed: false, loaded: false, short: true });
  assert.deepEqual(classifyRun(0, parseBenchOutput('| pp512 | 1 |\n| tg128 | 2 |'), [0, 0, 0]), { failed: false, loaded: false, short: false });
  assert.equal(classifyRun(1, parsed, [0, 0, 0]).failed, true, 'a non-zero exit still fails');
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
  const r = buildReport({}, ['x', 'y'], ['m'], samples, [['x', 'y']], { minSamples: DEFAULT_MIN_SAMPLES });
  assert.equal(r.cells.m.x.tg128.n, 3);
  assert.equal(r.cells.m.x.tg128.max, 12);
  assert.equal(r.cells.m.x.flagged_loaded_runs, 1);
  assert.equal(r.verdicts.find((v) => v.metric === 'tg128').verdict, 'slower');
});

test('regression: fewer than DEFAULT_MIN_SAMPLES clean samples gives "insufficient samples"', () => {
  assert.equal(DEFAULT_MIN_SAMPLES, 3);
  assert.equal(verdict(stats([30, 31]), stats([10, 11, 12]), DEFAULT_MIN_SAMPLES), 'insufficient samples');
  assert.equal(verdict(stats([30, 31, 32]), stats([10, 11, 12]), DEFAULT_MIN_SAMPLES), 'faster');
  assert.equal(verdict(stats([]), stats([10, 11, 12]), DEFAULT_MIN_SAMPLES), 'not run');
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

test('regression: a short tg run is not retried for being short and keeps its pp sample', () => {
  assert.equal(shouldRetry({ failed: false, loaded: false, short: true }, 1), false);
  const s = (tg, extra = {}) => ({ model: 'm', engine: 'x', pp: 100 + tg, tg, failed: false, flagged_loaded: false, ...extra });
  const r = buildReport({}, ['x'], ['m'], [s(10), s(11), s(5, { short_tg: true })], []);
  assert.equal(r.cells.m.x.pp512.n, 3, 'pp from the short run is kept');
  assert.equal(r.cells.m.x.tg128.n, 2, 'its tg is not');
  assert.equal(r.cells.m.x.short_tg_runs, 1);
});

test('regression: the load columns cover every attempt, the excluded loaded ones included', () => {
  const ok = { model: 'm', engine: 'x', pp: 1, tg: 1, failed: false, flagged_loaded: false, tries: [{ pre: 50, during: 80, post: 1 }, { pre: 1, during: 2, post: 1 }] };
  const loaded = { model: 'm', engine: 'x', pp: 1, tg: 1, failed: false, flagged_loaded: true, tries: [{ pre: 3, during: 95, post: 1 }] };
  const c = buildReport({}, ['x'], ['m'], [ok, loaded], []).cells.m.x;
  assert.equal(c.max_during_load_pct, 95, 'the load that caused the exclusion is reported');
  assert.equal(c.mean_pre_load_pct, 18, '(50 + 1 + 3) / 3');
  assert.equal(c.pp512.n, 1);
});

test('regression: idle-machine busy % is the same math with no child ticks', () => {
  assert.equal(otherBusyPct({ total: 0, idle: 0, child: 0 }, { total: 400, idle: 300, child: 0 }), 25);
});

test('regression: a short run that was also loaded is retried for the load, and its tg stays excluded', () => {
  assert.equal(shouldRetry({ failed: false, loaded: true, short: true }, 1), true);
  assert.equal(shouldRetry({ failed: false, loaded: true, short: true }, 3), false, 'MAX_ATTEMPTS');
  const shortRun = { model: 'm', engine: 'x', pp: 100, tg: 9, failed: false, flagged_loaded: false, short_tg: true };
  const c = buildReport({}, ['x'], ['m'], [shortRun], []).cells.m.x;
  assert.equal(c.pp512.n, 1);
  assert.equal(c.tg128.n, 0);
});

test('regression: kv and the load limit are exported for bench/decode-profile.mjs', async () => {
  const m = await import('./engines-bench.mjs');
  assert.deepEqual(m.kv('a=b'), ['a', 'b']);
  assert.equal(m.LOAD_LIMIT_PCT, 25, 'the limit decode-profile.mjs redoes a run above');
  assert.equal(typeof m.machineBusyPct, 'function');
  assert.equal(typeof m.loadavg, 'function');
});

// the llama-bench-method tg row (tg128_lb)

const BFI_BOTH_ROWS =
  '| model | size | backend | test | t/s |\n| m | 1 MiB | cpu | pp512 | 136.08 |\n| m | 1 MiB | cpu | tg128 | 25.17 |\n' +
  '| m | 1 MiB | cpu | tg128 (llama-bench method) | 27.40 |\nrates: ...\n';

test('parseBenchOutput reads both bfi tg rows into separate metrics', () => {
  assert.deepEqual(parseBenchOutput(BFI_BOTH_ROWS), { pp: 136.08, tg: 25.17, tg_lb: 27.4 });
});

test('regression: the old tg128 row is parsed unchanged, with or without the new row', () => {
  const old = '| m | 1 MiB | cpu | pp512 | 17.78 |\n| m | 1 MiB | cpu | tg128 | 9.54 |';
  assert.deepEqual(parseBenchOutput(old), { pp: 17.78, tg: 9.54 });
  assert.equal(parseBenchOutput(BFI_BOTH_ROWS).tg, 25.17, 'the labelled row is never taken for tg128');
  // A lone labelled row is no tg128 sample.
  assert.equal(parseBenchOutput('| m | 1 MiB | cpu | pp512 | 1 |\n| m | 1 MiB | cpu | tg128 (llama-bench method) | 3 |').tg, null);
});

test('the like-for-like verdict compares bfi tg128_lb with llama.cpp tg128, beside the unchanged tg128 verdicts', async () => {
  const { METRIC_LABELS } = await import('./engines-bench.mjs');
  const s = (engine, tg, extra = {}) => ({ model: 'm', engine, pp: 100, tg, failed: false, flagged_loaded: false, pre_load_pct: 0, ...extra });
  const samples = [
    // bfi: engine path 25 (below llama.cpp), llama-bench method 30 (above it)
    s('bfi', 25, { tg_lb: 30 }), s('bfi', 25.5, { tg_lb: 30.5 }), s('bfi', 26, { tg_lb: 31 }),
    s('llama', 28), s('llama', 28.5), s('llama', 29),
  ];
  const r = buildReport({}, ['bfi', 'llama'], ['m'], samples, [['bfi', 'llama']], { minSamples: DEFAULT_MIN_SAMPLES });
  const by = Object.fromEntries(r.verdicts.map((v) => [v.metric, v.verdict]));
  assert.equal(by.tg128, 'slower', 'bfi engine path incl. sampling vs llama tg128, kept');
  assert.equal(by.tg128_lb, 'faster', 'bfi tg128_lb vs llama tg128');
  assert.equal(r.cells.m.bfi.tg128_lb.median, 30.5);
  assert.equal(r.cells.m.llama.tg128_lb.n, 0);
  const reversed = buildReport({}, ['bfi', 'llama'], ['m'], samples, [['llama', 'bfi']], { minSamples: DEFAULT_MIN_SAMPLES });
  assert.equal(reversed.verdicts.find((v) => v.metric === 'tg128_lb').verdict, 'slower', 'the lb side is used whichever side bfi is on');
  const md = toMarkdown({ ...r, meta: {} });
  assert.ok(md.includes(METRIC_LABELS.tg128_lb) && md.includes(METRIC_LABELS.tg128), 'both appear in results.md');
  assert.ok(METRIC_LABELS.tg128_lb.includes('like-for-like') && METRIC_LABELS.tg128.includes('incl. sampling'));
});

test('regression: without a tg128_lb sample the verdict list is the old pp512 + tg128 pair', () => {
  const s = (engine, tg) => ({ model: 'm', engine, pp: 1, tg, failed: false, flagged_loaded: false });
  const r = buildReport({}, ['x', 'y'], ['m'], [s('x', 1), s('y', 2)], [['x', 'y']]);
  assert.deepEqual(r.verdicts.map((v) => v.metric), ['pp512', 'tg128']);
});

test('regression: the machine load is a percentage on every platform, not null off Linux', async () => {
  const busy = await machineBusyPct(100);
  assert.ok(busy !== null && busy >= 0 && busy <= 100, `got ${busy}`);
});
