// node --test bench/release-gate.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { buildReport } from './engines-bench.mjs';
import { cellGate, evaluateGate, parseArgs, EXIT, DEFAULT_THRESHOLD, DEFAULT_MIN_SAMPLES } from './release-gate.mjs';

const s = (engine, round, tg, extra = {}) => ({ round, model: 'm', engine, pp: 100, tg, failed: false, flagged_loaded: false, pre_load_pct: 0, ...extra });
/// A results.json as engines-bench.mjs writes it: one job, one thread count, pinned model hashes.
const report = (samples, { models = ['m'], engines = ['bfi_a', 'bfi_b'], meta = {} } = {}) =>
  buildReport({ threads: 4, pp: 512, tg: 128, rounds: 3, min_samples: 3, models_sha256: 'abc', bfi_a: 'A', bfi_b: 'B', ...meta }, engines, models, samples, []);
/// Three interleaved rounds a side: baseline ys, candidate xs.
const pair = (ys, xs) => [...ys.map((v, i) => s('bfi_a', i + 1, v)), ...xs.map((v, i) => s('bfi_b', i + 1, v))];

test('constants: the bar is a strict 5% over 3 clean samples, and only regression/invalid fail', () => {
  assert.equal(DEFAULT_THRESHOLD, 0.05);
  assert.equal(DEFAULT_MIN_SAMPLES, 3);
  assert.deepEqual(EXIT, { pass: 0, 'no-baseline': 0, noisy: 0, insufficient: 0, regression: 1, invalid: 2 });
});

test('gate boundaries: 5.1% separated regresses, 4.9% separated passes', () => {
  const regressed = evaluateGate(report(pair([99, 100, 101], [94.4, 94.9, 95.4])), 'bfi_b', 'bfi_a');
  assert.equal(regressed.status, 'regression');
  assert.equal(regressed.cells[0].drop, (100 - 94.9) / 100);
  assert.equal(regressed.cells[0].separated, true);
  const ok = evaluateGate(report(pair([99, 100, 101], [94.6, 95.1, 95.6])), 'bfi_b', 'bfi_a');
  assert.equal(ok.status, 'pass');
  assert.equal(ok.cells[0].separated, true, 'ranges separated, but the drop is under the bar');
});

test('5% exact is not a regression (the bar is strict)', () => {
  const g = evaluateGate(report(pair([99, 100, 101], [94.5, 95, 95.5])), 'bfi_b', 'bfi_a');
  assert.equal(g.cells[0].drop, 0.05);
  assert.equal(g.status, 'pass');
  // ...and it is one over a lower bar.
  assert.equal(evaluateGate(report(pair([99, 100, 101], [94.5, 95, 95.5])), 'bfi_b', 'bfi_a', { threshold: 0.04 }).status, 'regression');
});

test('noise: a >5% median drop with overlapping ranges is noisy, never a regression', () => {
  const g = evaluateGate(report(pair([99, 100, 101], [88, 94, 100])), 'bfi_b', 'bfi_a');
  assert.equal(g.cells[0].drop, 0.06);
  assert.equal(g.cells[0].separated, false, 'X max 100 reaches Y min 99');
  assert.equal(g.status, 'noisy');
  assert.equal(EXIT[g.status], 0, 'noise is reported, it does not block');
});

test('invalid rows: failed and loaded runs are excluded, and what is left can be insufficient', () => {
  const samples = [
    ...[99, 100, 101].map((v, i) => s('bfi_a', i + 1, v)),
    s('bfi_b', 1, 94), s('bfi_b', 2, 95),
    s('bfi_b', 3, 80, { failed: true, tg: null, pp: null }),
  ];
  const g = evaluateGate(report(samples), 'bfi_b', 'bfi_a');
  assert.equal(g.status, 'insufficient');
  assert.equal(EXIT[g.status], 0, 'too few clean samples is reported, not called a regression');
  // The same 80 as a clean sample would have been a regression: the exclusion is what is tested.
  assert.equal(evaluateGate(report(pair([99, 100, 101], [80, 94, 95])), 'bfi_b', 'bfi_a').status, 'regression');
});

test('invalid: broken or mismatched evidence is invalid, never a regression', () => {
  assert.equal(evaluateGate(null, 'bfi_b', 'bfi_a').status, 'invalid');
  assert.equal(evaluateGate({}, 'bfi_b', 'bfi_a').status, 'invalid');
  assert.equal(evaluateGate(report(pair([99, 100, 101], [94, 95, 96])), 'bfi_b', 'not_there').status, 'invalid');
  assert.equal(evaluateGate(report(pair([99, 100, 101], [94, 95, 96])), 'bfi_b', 'bfi_b').status, 'invalid', 'X and Y the same engine');
  assert.equal(evaluateGate(report(pair([99, 100, 101], [94, 95, 96]), { meta: { models_sha256: '' } }), 'bfi_b', 'bfi_a').status, 'invalid', 'model files not pinned by hash');
  assert.equal(evaluateGate(report(pair([99, 100, 101], [94, 95, 96]), { meta: { threads: undefined } }), 'bfi_b', 'bfi_a').status, 'invalid', 'thread count not recorded');
  // Different rounds a side: not one interleaved job.
  const skewed = [...[99, 100, 101].map((v, i) => s('bfi_a', i + 1, v)), ...[94, 95, 96].map((v, i) => s('bfi_b', i + 2, v))];
  assert.equal(evaluateGate(report(skewed), 'bfi_b', 'bfi_a').status, 'invalid');
  // A non-positive median.
  assert.equal(cellGate({ n: 3, median: 0, min: 0, max: 0 }, { n: 3, median: 100, min: 99, max: 101 }).status, 'invalid');
  assert.equal(EXIT.invalid, 2);
});

test('old/new engine order: the candidate is --x, whichever name or side it is on', () => {
  const r = report(pair([99, 100, 101], [94.4, 94.9, 95.4]));
  assert.equal(evaluateGate(r, 'bfi_b', 'bfi_a').status, 'regression', 'new b build against old a build');
  assert.equal(evaluateGate(r, 'bfi_a', 'bfi_b').status, 'pass', 'old against new is an improvement, never a regression');
  // Generic names: nothing about the gate is bfi-specific.
  const generic = report(
    [...[99, 100, 101].map((v, i) => s('old', i + 1, v)), ...[94.4, 94.9, 95.4].map((v, i) => s('new', i + 1, v))],
    { engines: ['old', 'new'], meta: { bfi_a: undefined, bfi_b: undefined } },
  );
  assert.equal(evaluateGate(generic, 'new', 'old').status, 'regression');
  assert.equal(evaluateGate(generic, 'old', 'new').status, 'pass');
});

test('no-baseline: identical revisions are reported as themselves and pass', () => {
  const g = evaluateGate(report(pair([99, 100, 101], [80, 81, 82]), { meta: { bfi_a: 'SAME', bfi_b: 'SAME' } }), 'bfi_b', 'bfi_a');
  assert.equal(g.status, 'no-baseline');
  assert.equal(EXIT[g.status], 0);
});

test('the decode metric is tg128_lb when both sides have it, else tg128', () => {
  const withLb = report(pair([99, 100, 101], [94, 95, 96]).map((r) => ({ ...r, tg_lb: r.tg })));
  assert.equal(evaluateGate(withLb, 'bfi_b', 'bfi_a').cells[0].metric, 'tg128_lb');
  assert.equal(evaluateGate(report(pair([99, 100, 101], [94, 95, 96])), 'bfi_b', 'bfi_a').cells[0].metric, 'tg128');
  // One side only: not like-for-like, stay on tg128.
  const oneSide = report([...[99, 100, 101].map((v, i) => s('bfi_a', i + 1, v, { tg_lb: v })), ...[94, 95, 96].map((v, i) => s('bfi_b', i + 1, v))]);
  assert.equal(evaluateGate(oneSide, 'bfi_b', 'bfi_a').cells[0].metric, 'tg128');
});

test('severity: a proven regression in any one model decides, then noisy, then insufficient', () => {
  const two = (bs, xs) => [...bs.map((v, i) => ({ ...s('bfi_a', i + 1, v), model: 'fast' })), ...xs.map((v, i) => ({ ...s('bfi_b', i + 1, v), model: 'fast' }))];
  const models = ['fast', 'slow'];
  const mk = (fastB, slowB) =>
    report(
      [
        ...two([99, 100, 101], fastB),
        ...[49, 50, 51].map((v, i) => ({ ...s('bfi_a', i + 1, v), model: 'slow' })),
        ...slowB.map((v, i) => ({ ...s('bfi_b', i + 1, v), model: 'slow' })),
      ],
      { models },
    );
  assert.equal(evaluateGate(mk([99, 100, 101], [44.4, 44.9, 45.4]), 'bfi_b', 'bfi_a').status, 'regression', 'slow regresses');
  assert.equal(evaluateGate(mk([88, 94, 100], [49, 50, 51]), 'bfi_b', 'bfi_a').status, 'noisy', 'fast is noisy');
  assert.equal(evaluateGate(mk([99, 100, 101], [49, 50, 51]), 'bfi_b', 'bfi_a').status, 'pass');
});

test('parseArgs requires the compared engines and a sane threshold', () => {
  assert.deepEqual(parseArgs(['--results', 'r.json', '--x', 'b', '--y', 'a', '--threshold', '0.1', '--min-samples', '5', '--out', 'o']), {
    results: 'r.json', x: 'b', y: 'a', out: 'o', threshold: 0.1, minSamples: 5,
  });
  assert.throws(() => parseArgs(['--results', 'r.json', '--x', 'b']));
  assert.throws(() => parseArgs(['--results', 'r.json', '--x', 'b', '--y', 'a', '--threshold', '2']));
  assert.throws(() => parseArgs(['--nope', 'x']));
});
