// Run: node --test bench/embed-verdict.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

import { CHUNKS, LISTS, QUERIES, judge, setFailures } from './embed-verdict.mjs';

/** 300 ranks: each `[rank, count]` in turn, then 0. */
const ranks = (...runs) => {
  const list = runs.flatMap(([rank, count]) => Array(count).fill(rank));
  return [...list, ...Array(QUERIES - list.length).fill(0)];
};
const all = (list = ranks()) => Object.fromEntries(LISTS.map((name) => [name, list]));
/** The failures when one bfi list is `bfi` and every other one is `llama`. */
const failuresOf = (bfi, llama) => judge({ ...all(llama), 'bfi, plain': bfi }).failures;

test('regression: the set must hold 1172 chunks and 300 queries', () => {
  const set = (chunks, queries) => ({ chunks: Array(chunks).fill({}), queries: Array(queries).fill({}) });
  assert.deepEqual(setFailures(set(CHUNKS, QUERIES)), []);
  assert.deepEqual(setFailures(set(1171, 301)), ['1171 chunks, not 1172', '301 queries, not 300']);
  assert.deepEqual(setFailures({}), ['no list of chunks, not 1172', 'no list of queries, not 300']);
});

test('regression: the search must write keyword and all eight lists by meaning', () => {
  assert.deepEqual(LISTS, [
    'keyword',
    'bfi, instruction', 'bfi, plain', 'llama.cpp, instruction', 'llama.cpp, plain',
    'bfi, instruction + keyword', 'bfi, plain + keyword', 'llama.cpp, instruction + keyword', 'llama.cpp, plain + keyword',
  ]);
  assert.deepEqual(judge(all()).failures, []);
  for (const name of LISTS) {
    const given = all();
    delete given[name];
    assert.deepEqual(judge(given).failures, [`${name}: absent`]);
  }
  assert.equal(judge({}).failures.length, LISTS.length);
  assert.equal(judge(null).failures.length, LISTS.length);
});

test('regression: a list that is not 300 integers from 0 to 10 fails with what it holds', () => {
  const failure = (list) => judge({ ...all(), keyword: list }).failures;
  const withFirst = (x) => [x, ...ranks().slice(1)];
  assert.deepEqual(failure(ranks().slice(1)), ['keyword: 299 ranks, not 300']);
  assert.deepEqual(failure([...ranks(), 0]), ['keyword: 301 ranks, not 300']);
  assert.deepEqual(failure('none'), ['keyword: not a list but "none"']);
  assert.deepEqual(failure(null), ['keyword: not a list but null']);
  for (const [bad, shown] of [[NaN, 'NaN'], [-1, '-1'], [11, '11'], [1.5, '1.5'], [null, 'null'], ['1', '"1"'], [undefined, 'undefined']]) {
    assert.deepEqual(failure(withFirst(bad)), [`keyword: rank 0 is ${shown}, not an integer from 0 to 10`]);
  }
  assert.deepEqual(failure(withFirst(0)), []);
  assert.deepEqual(failure(withFirst(10)), []);
});

test('regression: found first may be 3 questions apart, not 4', () => {
  assert.deepEqual(failuresOf(ranks([1, 3]), ranks([2, 3])), []);
  assert.deepEqual(failuresOf(ranks([1, 4]), ranks([2, 4])), ['bfi, plain against llama.cpp, plain: first 4 vs 0 (at most 3 apart)']);
});

test('regression: found among the first ten may be 3 questions apart, not 4', () => {
  assert.deepEqual(failuresOf(ranks([10, 3]), ranks()), []);
  assert.deepEqual(failuresOf(ranks(), ranks([10, 4])), ['bfi, plain against llama.cpp, plain: first ten 0 vs 4 (at most 3 apart)']);
});

test('regression: MRR@10 may be 0.01 apart, not more', () => {
  // 8 answers at rank 8 instead of 2 are 3 of 300 reciprocal ranks
  assert.deepEqual(failuresOf(ranks([8, 8], [9, 1]), ranks([2, 8], [9, 1])), []);
  assert.deepEqual(failuresOf(ranks([8, 8], [10, 1]), ranks([2, 8], [9, 1])), ['bfi, plain against llama.cpp, plain: MRR@10 0.003667 vs 0.013704 (at most 0.01 apart)']);
});

test('regression: an MRR@10 exactly 0.01 apart is not put over the limit by rounding', () => {
  // as floats, 150/300 - 147/300 is more than 0.01
  assert.deepEqual(failuresOf(ranks([1, 147]), ranks([1, 150])), []);
});

test('regression: every bfi list is compared with the llama.cpp list of the same search', () => {
  for (const name of LISTS.filter((n) => n.startsWith('bfi'))) {
    const { failures } = judge({ ...all(), [name]: ranks([1, 4]) });
    assert.equal(failures.length, 1);
    assert.ok(failures[0].startsWith(`${name} against ${name.replace('bfi', 'llama.cpp')}: first 4 vs 0`), failures[0]);
  }
});
