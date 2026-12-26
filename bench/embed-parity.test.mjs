// Run: node --test bench/embed-parity.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

import { TEXTS, instructed } from './embed-parity-texts.mjs';
import { END, INPUT_LIMIT, composed, floatRatioOf, keptOf, markdown, ratio, verdict } from './embed-parity.mjs';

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

test('a ratio that is no finite number is null', () => {
  assert.equal(ratio(3, 2), 1.5);
  assert.equal(ratio(0, 2), 0);
  assert.equal(ratio(1, 0), null);
  assert.equal(ratio(0, 0), null);
  assert.equal(floatRatioOf([]), null);
  assert.equal(floatRatioOf([{ bfiFloat: 1, llamaFloat: 1 }, { bfiFloat: 5, llamaFloat: 3 }]), 1.5);
});

test('a distance just under zero counts as zero in a ratio, and one that is no number does not', () => {
  assert.equal(floatRatioOf([{ bfiFloat: -2e-16, llamaFloat: 1 }]), 0);
  assert.equal(floatRatioOf([{ bfiFloat: 1, llamaFloat: -2e-16 }]), null);
  assert.equal(floatRatioOf([{ bfiFloat: -1, llamaFloat: 1 }, { bfiFloat: 1, llamaFloat: 1 }]), 0.5);
  for (const bad of [NaN, Infinity, -Infinity]) {
    assert.equal(floatRatioOf([{ bfiFloat: bad, llamaFloat: 1 }]), null);
    assert.equal(floatRatioOf([{ bfiFloat: 1, llamaFloat: bad }]), null);
  }
  // sqrt(3) * sqrt(3) is just under 3, so this vector's cosine with itself is just over 1.
  const over = { ...row(0), vector: [1, 1, 1] };
  const result = verdict(['a'], rows({ bfi: [over], llama: [{ ...row(0), vector: [1, 0, 0] }], float: [over] }));
  assert.ok(result.rows[0].bfiFloat < 0);
  assert.equal(result.rows[0].floatRatio, 0);
  assert.equal(result.floatRatio, 0);
});

test('the real texts hold the empty one by the name the second float ratio leaves out', () => {
  assert.deepEqual(TEXTS.filter((t) => t.name === 'empty').map((t) => t.text), ['']);
});

test('the empty text cannot hide that the others are too far from the float weights', () => {
  const result = verdict(['a', 'empty'], {
    bfi: [row(0.03), row(0.02)],
    llama: [row(0.02), row(0.04)],
    float: [row(0), row(0)],
    official: [[1, 2, END], [1, 2, END]],
  });
  assert.ok(result.floatRatio < 1, 'the limit over every text passes');
  assert.ok(Math.abs(result.floatRatioWithoutEmpty - 2.25) < 1e-2);
  assert.equal(result.failures.length, 1);
  assert.match(result.failures[0], /2\.25 times .*without the text named empty, at most 1\.5/);
  assert.match(markdown(result, 2), /\*\*FAIL\*\*.* 0\.65 times llama\.cpp's, and 2\.25 times without/);
  assert.match(markdown(result, 2), /\| a \|.*\| 2\.25 \|.*\n\| empty \|.*\| 0\.25 \|/);
});

test('a zero distance of llama.cpp from the float weights fails, and is reported as n/a', () => {
  for (const angle of [0.01, 0]) {
    const result = verdict(['a'], rows({ bfi: [row(angle)], float: [row(0)] }));
    assert.equal(result.rows[0].floatRatio, null);
    assert.equal(result.floatRatio, null);
    assert.equal(result.floatRatioWithoutEmpty, null);
    assert.equal(result.failures.filter((f) => f.includes('cannot be measured')).length, 2);
    assert.match(markdown(result, 2), /is n\/a times.*and n\/a times(.*\n)*\| a \|.*\| n\/a \|/);
  }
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
