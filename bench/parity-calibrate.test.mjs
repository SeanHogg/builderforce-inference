// Run: node --test bench/parity-calibrate.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

import { detectable, pooledRatios, tailProbability } from './parity-calibrate.mjs';
import { compareRun } from './arch-parity.mjs';
import { ERROR_FACTORS, ratiosOf, selfRatios } from './parity-verdict.mjs';
import { PROMPTS } from './parity-prompts.mjs';

const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);

// Eight steps of two candidates, every log-prob `error(step)` off a reference at -1 and -2.
const stepsOff = (error) => Array.from({ length: 8 }, (_, i) => ({ id: 3, top: [{ id: 3, logprob: -1 - error(i) }, { id: 4, logprob: -2 - error(i) }] }));
const result = (errors, name = 'm/prose') => {
  const [plain, ...controls] = errors.map(stepsOff);
  const forced = Array.from({ length: 8 }, () => ({ argmax: 3, argmax_logprob: -1, logprobs: [-1, -2] }));
  return {
    name,
    llama: { prompt: [1], generated: Array(8).fill(3), steps: plain },
    bfi: { tokenized: [1], generated: Array(8).fill(3), forced },
    controls: controls.map((steps, i) => ({ name: `c${i}`, steps })),
    reference: { type: 'F32', steps: stepsOff(() => 0) },
  };
};

test('selfRatios judges each distinct llama.cpp run against its other runs', () => {
  const [plain, control] = selfRatios(result([() => 0.1, (i) => (i === 2 ? 0.6 : 0.2), () => 0.1])); // the last repeats the plain run
  assert.deepEqual([plain.run, control.run], ['plain', 'c0']);
  near(plain.mean, 0.1 / 0.25);
  near(control.mean, 2.5);
  near(control.steps[2], 6);
  near(plain.steps[2], 0.1 / 0.6);
  assert.deepEqual(selfRatios(result([() => 0.1, () => 0.1])), [], 'one distinct run says nothing');
});

test('selfRatios does not read bfi', () => {
  const r = result([() => 0.1, () => 0.2]);
  assert.deepEqual(selfRatios({ ...r, bfi: undefined }), selfRatios(r));
});

test('pooledRatios counts a repeated CI run once and other models apart', () => {
  const r = result([() => 0.1, () => 0.2]);
  assert.equal(pooledRatios([r, structuredClone(r)]).mean.length, 2);
  assert.equal(pooledRatios([r, result([() => 0.1, () => 0.2], 'n/prose')]).step.length, 32);
});

test('the saved ratios calibrate as the full results do, and hold bfi\'s apart', () => {
  const r = result([() => 0.1, (i) => (i === 2 ? 0.3 : 0.12)]);
  const full = { ...compareRun(r.name, r.llama, { ...r.bfi, forced: r.bfi.forced.map((f) => ({ ...f, argmax_logprob: -1.05, logprobs: [-1.05, -2.05] })) }, r.controls, r.reference), controls: r.controls, reference: r.reference };
  const saved = JSON.parse(JSON.stringify(ratiosOf(full)));
  assert.deepEqual(pooledRatios([saved]), pooledRatios([full]));
  assert.deepEqual([saved.name, saved.n], ['m/prose', 8]);
  near(saved.bfi.mean, 0.05 / 0.1425);
  near(saved.bfi.steps[2], 0.05 / 0.2);
});

test('tailProbability continues a power law and counts inside the sample', () => {
  const n = 2000;
  const pareto = Array.from({ length: n }, (_, i) => ((i + 0.5) / n) ** (-1 / 5)); // P(x > t) = t^-5
  near(Math.log10(tailProbability(pareto, 10)), -5, 0.2);
  near(tailProbability(pareto, 1.2), 1.2 ** -5, 1e-3);
  assert.throws(() => tailProbability([1, 2, 3], 4), /too few/);
});

test('detectable finds the size at which the verdict starts to fail', () => {
  const r = result([() => 0.1, () => 0.1]);
  near(detectable(r, (_, size) => size), ERROR_FACTORS.mean * 0.1, 0.01);
  near(detectable(r, (i, size) => (i === 1 ? size : 0)), ERROR_FACTORS.step * 0.1, 0.01);
});

test('every prompt has a unique name, a reason, and a text or a chat', () => {
  assert.equal(new Set(PROMPTS.map((p) => p.name)).size, PROMPTS.length);
  for (const p of PROMPTS) assert.ok(p.why && Boolean(p.text) !== Boolean(p.messages), p.name);
  assert.ok(PROMPTS.some((p) => p.minTokens > 512), "one longer than gemma3's window");
  assert.ok(PROMPTS.some((p) => /[^\x00-\x7f]/.test(p.text ?? '')), 'one with multi-byte characters');
});
