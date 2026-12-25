// Run: node --test bench/arch-parity.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { parseParityArgs, firstDivergence, compareRun, toMarkdown, N_TOKENS } from './arch-parity.mjs';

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
