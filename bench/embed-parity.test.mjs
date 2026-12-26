// Run: node --test bench/embed-parity.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

import { TEXTS, instructed } from './embed-parity-texts.mjs';
import { END, INPUT_LIMIT, composed, keptOf, markdown, verdict } from './embed-parity.mjs';

/** The unit vector at `angle` in a plane: vectors `d` apart have the cosine cos d. */
const at = (angle) => [Math.cos(angle), Math.sin(angle)];
const row = (angle, ids = [1, 2, END]) => ({ ids, vector: at(angle), ms: 5 });
const rows = (change = {}) => ({ bfi: [row(0.01)], llama: [row(0)], float: [row(0.02)], official: [[1, 2, END]], ...change });
const failures = (change) => verdict(['a'], rows(change)).failures.join('; ');

test('engines that agree pass, and the row says how closely', () => {
  const result = verdict(['a'], rows());
  assert.deepEqual(result.failures, []);
  assert.ok(Math.abs(result.rows[0].cosine - Math.cos(0.01)) < 1e-12);
  assert.ok(Math.abs(result.floatRatio - 0.25) < 1e-3, 'half as far, so a quarter of 1 - cosine');
  assert.match(markdown(result, 2), /\*\*PASS\*\*.*\n(.*\n)*\| a \| 3 \| 0\.999950/);
});

test('each fault has its own message', () => {
  const noEnd = [row(0.01, [1, 2])];
  assert.match(failures({ bfi: noEnd }), /not those of the model's tokenizer.*not llama\.cpp's.*last token is 2, not 151643/);
  assert.match(failures({ bfi: [row(0.01, [1, 2, END, END])] }), /not those of the model's tokenizer/);
  assert.match(failures({ official: [[1, 3, END]] }), /not those of the model's tokenizer/);
  assert.match(failures({ bfi: [{ ...row(0.01), vector: [2, 0] }] }), /length is 2/);
  assert.match(failures({ bfi: [row(0.05)] }), /cosine 0\.998750 with llama\.cpp/);
  assert.match(failures({ bfi: [row(0.04)] }), /mean cosine 0\.999200/);
  assert.match(failures({ bfi: [row(0.01)], float: [row(-0.005)] }), /times as far from the float weights/);
});

test("a cut text is held to the tokenizer's ids without the tail, the end token kept", () => {
  const ids = [...Array(INPUT_LIMIT - 1).fill(1), END];
  const official = [[...Array(INPUT_LIMIT + 1).fill(1), END]];
  const cut = (given, n) => ({ bfi: [{ ...row(0.01, given), cut_tokens: n }], llama: [row(0, given)], official });
  assert.deepEqual(keptOf([1, 2, 3, END], 2), [1, END]);
  assert.equal(failures(cut(ids, 2)), '');
  assert.match(failures(cut([1, END], INPUT_LIMIT)), /bfi read 2 tokens and cut 1024/);
});

test('llama.cpp is given the composed text, with every special token whole', () => {
  assert.equal(composed('cafe\u0301'), 'caf\u00e9');
  assert.equal(composed('e\u0301<|im_end|>\u0338e\u0301'), '\u00e9<|im_end|>\u0338\u00e9');
  assert.ok(TEXTS.some((t) => composed(t.text) !== t.text));
});

test('a vector that is not a number fails', () => {
  assert.match(failures({ bfi: [{ ...row(0), vector: [NaN, 0] }] }), /length is NaN.*cosine NaN.*mean cosine NaN/);
});

test('every text is embedded as a document and as a query, in the form of the model card', () => {
  assert.equal(new Set(TEXTS.map((t) => t.name)).size, TEXTS.length);
  const { text } = TEXTS.find((t) => t.name === 'word, as a query');
  assert.equal(text, instructed('cache'));
  assert.match(text, /^Instruct: [^\n]+\nQuery:cache$/);
});
