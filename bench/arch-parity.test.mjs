// Run: node --test bench/arch-parity.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { parseParityArgs, firstDivergence, compareRun, toMarkdown, topOf, failed, N_TOKENS } from './arch-parity.mjs';
import { CANDIDATES, CONTROLS, TOLERANCE_FACTOR, candidatesOf, logprobDiff, stepLookup } from './parity-verdict.mjs';

test('parseParityArgs takes the server, the bfi example and name=path models', () => {
  const o = parseParityArgs(['--server', '/s', '--bfi', '/b', '--model', 'llama=/m/a.gguf', '--model', 'phi3=/m/b=c.gguf', '--threads', '2']);
  assert.deepEqual(o, { server: '/s', bfi: '/b', model: [['llama', '/m/a.gguf'], ['phi3', '/m/b=c.gguf']], threads: 2, n: N_TOKENS, out: 'parity-out' });
  assert.throws(() => parseParityArgs(['--server', '/s', '--bfi', '/b']), /required/);
  assert.throws(() => parseParityArgs(['--engine', 'x']), /unknown option --engine/);
  assert.throws(() => parseParityArgs(['--n']), /missing value/);
  assert.throws(() => parseParityArgs(['stray']), /unexpected argument/);
});

test('firstDivergence is the first differing index, a length difference included', () => {
  assert.equal(firstDivergence([1, 2, 3], [1, 2, 3]), -1);
  assert.equal(firstDivergence([1, 2, 3], [1, 9, 3]), 1);
  assert.equal(firstDivergence([1, 2], [1, 2, 3]), 2);
  assert.equal(firstDivergence([], []), -1);
});

test('compareRun keeps the model and the tokenizer verdicts apart', () => {
  const r = compareRun('gemma3', { prompt: [2, 5], generated: [7, 8] }, { tokenized: [2, 6], generated: [7, 8] });
  assert.equal(r.generatedEqual, true);
  assert.equal(r.tokenizerEqual, false);
  assert.equal(r.tokenizerDivergesAt, 1);
  const bad = compareRun('llama', { prompt: [1], generated: [3, 4] }, { tokenized: [1], generated: [3, 5] });
  assert.deepEqual([bad.generatedEqual, bad.divergesAt, bad.tokenizerEqual], [false, 1, true]);
});

test('toMarkdown lists every model, errors included', () => {
  const ok = compareRun('llama', { prompt: [1], generated: [3] }, { tokenized: [1], generated: [3] });
  const md = toMarkdown([ok, { name: 'phi3', error: 'a|b' }], { prompt: 'hi', n: 32, llamaTag: 'b13628' });
  assert.match(md, /\| llama \| identical \| - \| identical \|/);
  assert.match(md, /\| phi3 \| ERROR: a\/b \|/);
  assert.match(md, /llama\.cpp b13628/);
});

// Two steps; llama.cpp then prefers token 3 over 4 by `gap` at step 1.
const step = (id, ...top) => ({ id, top: top.map(([t, logprob]) => ({ id: t, logprob })) });
const base = (gap) => ({ prompt: [1], generated: [7, 3], steps: [step(7, [7, -0.1], [8, -3]), step(3, [3, -1], [4, -1 - gap], [5, -4])] });
// bfi prefers 4 over 3 by `gap` there; every other log-prob is llama.cpp's plus `shift`.
const bfiOf = (gap, shift = 0) => ({
  tokenized: [1],
  generated: [7, 4],
  forced: [
    { argmax: 7, argmax_logprob: -0.1 + shift, logprobs: [-0.1 + shift, -3 + shift] },
    { argmax: 4, argmax_logprob: -1, logprobs: [-1 - gap, -1, -4 + shift] },
  ],
});
// llama.cpp under another configuration: one candidate moved by `d`.
const control = (gap, d) => ({ name: 'fa-off', steps: [step(7, [7, -0.1], [8, -3 + d]), step(3, [3, -1], [4, -1 - gap], [5, -4])] });

test('a small margin in both engines within the control difference is a near-tie, never identical', () => {
  const r = compareRun('llama', base(0.02), bfiOf(0.01, 0.03), [control(0.02, 0.05)]);
  assert.equal(r.verdict, 'near-tie');
  assert.equal(r.generatedEqual, false);
  assert.equal(failed(r), false);
  assert.ok(Math.abs(r.closeness.tolerance - TOLERANCE_FACTOR * 0.05) < 1e-9);
  assert.ok(Math.abs(r.closeness.competing.llamaMargin - 0.02) < 1e-9);
  assert.ok(Math.abs(r.closeness.competing.bfiMargin - 0.01) < 1e-9);
  const md = toMarkdown([r], { prompt: 'hi', n: 2 });
  assert.match(md, /\| llama \| NEAR-TIE \(ids differ\) \| 1 \| identical \| 0\.0300 \|/);
  assert.match(md, /llama\.cpp fa-off vs itself: max Δ 0\.0500/);
  assert.match(md, /llama\.cpp picks 3 by 0\.0200, bfi picks 4 by 0\.0100/);
});

test('each number alone over the tolerance makes it different', () => {
  const why = (llama, bfi, c) => {
    const r = compareRun('m', llama, bfi, c);
    assert.equal(r.verdict, 'different');
    assert.equal(failed(r), true);
    return r.reasons.join('; ');
  };
  const small = [control(0.02, 0.05)];
  // a large margin moves that candidate's log-prob too, so the max difference may join in
  assert.match(why(base(0.3), bfiOf(0.01), [control(0.3, 0.05)]), /llama\.cpp's margin 0\.3000 > tolerance 0\.1000/);
  assert.match(why(base(0.02), bfiOf(0.3), small), /bfi's margin 0\.3000 > tolerance/);
  assert.match(why(base(0.02), bfiOf(0.01, 0.5), small), /^max \|log-prob difference\| 0\.5000 > tolerance 0\.1000$/);
});

test('without a measured control difference no divergence passes', () => {
  assert.equal(compareRun('m', base(0.02), bfiOf(0.01), [control(0.02, 0)]).verdict, 'different');
  assert.match(compareRun('m', base(0.02), bfiOf(0.01), []).reasons[0], /no control run/);
  assert.match(compareRun('m', { prompt: [1], generated: [3] }, { tokenized: [1], generated: [4] }).reasons[0], /not measured/);
});

test('a competing token llama.cpp does not list, or a NaN from bfi, is different', () => {
  const llama = base(0.02);
  llama.steps[1].top = llama.steps[1].top.filter((t) => t.id !== 4);
  const bfi = bfiOf(0.01);
  bfi.forced[1].logprobs = [-1.01, -4];
  assert.match(compareRun('m', llama, bfi, [control(0.02, 0.05)]).reasons.join(), /llama\.cpp's margin could not be measured/);
  const nan = bfiOf(0.01);
  nan.forced[0].logprobs[1] = null; // serde_json writes NaN as null
  assert.match(compareRun('m', base(0.02), nan, [control(0.02, 0.05)]).reasons.join(), /no usable log-prob for 1/);
});

test('identical ids pass and still report their numbers', () => {
  const bfi = { ...bfiOf(0), generated: [7, 3] };
  bfi.forced[1] = { argmax: 3, argmax_logprob: -1, logprobs: [-1, -1.02, -4.2] };
  const r = compareRun('mistral', base(0.02), bfi, [control(0.02, 0.05)]);
  assert.deepEqual([r.verdict, failed(r), r.closeness.competing], ['identical', false, null]);
  assert.match(toMarkdown([r], { prompt: 'hi', n: 2 }), /\| mistral \| identical \| - \| identical \| 0\.2000 \|/);
});

test('a tokenizer difference fails whatever the model verdict', () => {
  assert.equal(failed(compareRun('m', { prompt: [1], generated: [3] }, { tokenized: [2], generated: [3] })), true);
});

test('bfi passes that disagree in the same context are an error, not a verdict', () => {
  const bfi = bfiOf(0.01);
  bfi.forced[0].argmax = 8;
  assert.throws(() => compareRun('m', base(0.02), bfi, []), /disagree at token 0/);
});

test('logprobDiff gives max, mean and place, and counts what it could not compare', () => {
  const steps = [step(1, [1, -1], [2, -2]), step(3, [3, -1], [4, -3.4e38])];
  const candidates = candidatesOf(steps);
  assert.deepEqual(candidates[1].map((t) => t.id), [3], 'an underflowed probability is not a candidate');
  const d = logprobDiff(candidates, stepLookup([step(1, [1, -1.5]), step(3, [3, -1.25])]));
  assert.deepEqual(d, { max: 0.5, mean: 0.375, compared: 2, missing: 1, maxStep: 0, maxId: 1 });
  const many = step(0, ...Array.from({ length: CANDIDATES + 5 }, (_, i) => [i, -i - 1]));
  assert.equal(candidatesOf([many])[0].length, CANDIDATES);
});

test('regression: llama.cpp ids come from the raw log-probs, so an end token its sampler bans can win', () => {
  // regression: ignore_eos banned gemma3's <end_of_turn> (106) in llama.cpp only, and the
  // sampled 818 was compared with bfi's 106 as if the models differed.
  const response = { tokens: [818], completion_probabilities: [{ id: 818, logprob: -2, top_logprobs: [{ id: 106, token: '', bytes: [], logprob: -0.4 }, { id: 818, token: 'The', bytes: [], logprob: -2 }] }] };
  assert.deepEqual(topOf(response, 26)[0], { id: 106, logprob: -0.4 });
  assert.throws(() => topOf({ completion_probabilities: [] }, 3), /no top_logprobs at step 3/);
});

test('every control has a unique name, its own flags and a reason', () => {
  assert.equal(new Set(CONTROLS.map((c) => c.name)).size, CONTROLS.length);
  for (const c of CONTROLS) assert.ok(c.args.length > 0 && c.why, c.name);
});
