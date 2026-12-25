import assert from 'node:assert/strict';
import { test } from 'node:test';

import { chance, interval, METRICS, report } from './embed-quality-report.mjs';
import { firstSentence, pickFiles, pickQueries, split, usable } from './embed-quality-set.mjs';

test('a Rust doc comment becomes the question and leaves the code', () => {
  const { text, found } = split('//! File.\nuse a;\n\n/// Adds the two [`Numbers`], e.g. for a sum. More.\n#[inline]\npub(crate) fn plus(a: u8) {\n    // why\n    a\n}\n/// A field.\nx: u8,\n', true);
  assert.deepEqual(found, [{ query: 'Adds the two Numbers, e.g. for a sum', name: 'plus', line: 4 }]);
  assert.equal(text, 'use a;\n\n#[inline]\npub(crate) fn plus(a: u8) {\n    a\n}\nx: u8,\n');
});

test('a JSDoc comment on a function or a method, one line or several', () => {
  const source = '/**\n * Returns the {@link Foo} of a\n * given path.\n * @param p the path\n */\nexport function fooOf(p) {}\nclass A {\n  /** Closes all of it! */\n  public async close(): void {}\n  /* plain */\n  other() {}\n}\n';
  const { text, found } = split(source, false);
  assert.deepEqual(found, [{ query: 'Returns the Foo of a given path', name: 'fooOf', line: 1 }, { query: 'Closes all of it', name: 'close', line: 3 }]);
  assert.ok(!/\/\*|\*\//.test(text));
});

test('a question has enough words and not the name of its function', () => {
  assert.equal(firstSentence(['One.', '', 'Two.']), 'One');
  assert.ok(usable({ query: 'adds one number to another', name: 'plus' }));
  assert.ok(!usable({ query: 'adds numbers', name: 'plus' }));
  assert.ok(!usable({ query: 'what Plus does with two numbers', name: 'plus' }));
});

test('files and questions are picked by hash, and each question has one answer', () => {
  const chunks = ['a', 'b', 'c'].flatMap((path) => [1, 11].map((startLine) => ({ path, startLine, endLine: startLine + 5 })));
  const q = (query, path, line) => ({ query, path, line, name: 'zz' });
  const found = [q('one two three four five', 'a', 2), q('one two three four five', 'b', 2), q('six seven eight nine ten', 'c', 12), q('in no chunk of the file', 'c', 8)];
  assert.deepEqual(pickQueries(found, chunks, 10), [found[2]]);
  assert.deepEqual(pickFiles(found, chunks, { chunks: 5, queries: 1 }), ['c'], 'the others hold no question');

  // regression: files were drawn until there were chunks enough, whatever questions they held.
  const each = ['a', 'b', 'c'].map((path) => q(`what does the function in ${path}`, path, 2));
  const picked = pickFiles(each, chunks, { chunks: 1, queries: 2 });
  assert.equal(picked.length, 2);
  assert.deepEqual(pickFiles(each.toReversed(), chunks.toReversed(), { chunks: 1, queries: 2 }), picked);
  assert.equal(pickFiles(each, chunks, { chunks: 5, queries: 1 }).length, 3);
});

test('the metrics, their intervals and what chance gives', () => {
  assert.deepEqual([1, 4, 0].map(METRICS['MRR@10']), [1, 0.25, 0]);
  assert.deepEqual([1, 4, 0].map(METRICS['recall@10']), [1, 1, 0]);
  assert.deepEqual(interval([1, 1, 1]), [1, 1]);
  const [low, high] = interval(Array.from({ length: 200 }, (_, i) => i % 2));
  assert.ok(low > 0.42 && low < 0.45 && high > 0.55 && high < 0.58, `${low} ${high}`);
  assert.equal(chance(1000)['recall@10'], 0.01);
  const queries = [{ path: 'rust/a.rs' }, { path: 'ts/b.ts' }];
  const text = report({ queries, chunks: Array(1000) }, { keyword: [0, 2], other: [1, 2] });
  assert.match(text, /All: 2 questions[^]*\| other \| 0\.500 \(.*\) \| 1\.000 \(1\.000-1\.000\) \| 0\.750 .* \| \+0\.500 /);
  assert.match(text, /Only rust: 1 questions[^]*\| keyword \| 0\.000 [^]*Only ts: 1 questions[^]*\| other \| 0\.000 .* \| 0\.500 .* \| \+0\.000 /);
});
