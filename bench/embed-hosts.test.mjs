// Run: node --test bench/embed-hosts.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

import { compare, markdown } from './embed-hosts.mjs';

const at = (angle) => [Math.cos(angle), Math.sin(angle)];
const engine = (tokens, angle = 0) => ({ ids: Array(tokens).fill(1), vector: at(angle) });
const response = (tokens, angle = 0, revision = 'r3', cut) => ({ data: [{ embedding: at(angle), cut_tokens: cut }], usage: { prompt_tokens: tokens }, bfi: { revision } });
// bfi-web names a revision of its own; a response given any other than 'r3' keeps it.
const asWeb = (r) => (r.bfi.revision === 'r3' ? { ...r, bfi: { revision: 'r3-web' } } : r);
const both = (e, node, web = node) => compare(['a'], [e], { 'bfi-node': [node], 'bfi-web': [asWeb(web)] });
const failures = (...args) => both(...args).failures.join('; ');

test('hosts that read and embed what the Engine does pass', () => {
  assert.equal(failures(engine(1024), response(1024, 0.01)), '');
});

test('another vector, token count or revision is named with its host', () => {
  assert.match(failures(engine(9), response(9, 0.02), response(9)), /^a, bfi-node: cosine 0\.999800 with the Engine$/);
  assert.match(failures(engine(9), response(8), response(9)), /^a, bfi-node: 8 tokens read of 9$/);
  assert.match(failures(engine(9), response(9), response(9, 0, 'r2')), /^a, bfi-web: revision r2$/);
});

test("regression: a host that names the other's revision fails", () => {
  // regression: both hosts said r3 for vectors that must not share an index.
  const of = (host, revision) => compare(['a'], [engine(9)], { [host]: [response(9, 0, revision)] }).failures;
  assert.deepEqual([of('bfi-node', 'r3'), of('bfi-web', 'r3-web')], [[], []]);
  assert.deepEqual(of('bfi-node', 'r3-web'), ['a, bfi-node: revision r3-web']);
  assert.deepEqual(of('bfi-web', 'r3'), ['a, bfi-web: revision r3']);
});

test("the two hosts' vectors have verdicts of their own", () => {
  const web = both(engine(9), response(9), response(9, 0.02));
  assert.deepEqual([web.failures, web.webVectors], [[], ['a, bfi-web: cosine 0.999800 with the Engine']]);
  assert.match(markdown(web), /^\*\*PASS\*\*: bfi-node.*\n\n\*\*NOT MET\*\*: bfi-web's vectors within 0\.9999 .*: 0\.999800\.\n/);
  assert.match(markdown(both(engine(9), response(9, 0.02), response(9))), /^\*\*FAIL\*\*: bfi-node.*\n\n\*\*MET\*\*: bfi-web/);
});

test('a cut text is held to the other host, and its distance from the whole text is only shown', () => {
  const e = engine(2000, 0.5);
  const cut = (angle) => response(1024, angle, 'r3', 976);
  assert.equal(failures(e, cut()), '');
  assert.match(both(e, cut(), cut(0.02)).webVectors[0], /cosine 0\.999800 with bfi-node/);
  assert.match(failures(e, cut(), response(1024)), /^a, bfi-web: cut_tokens undefined for 2000 tokens$/);
  assert.match(failures(e, response(2000)), /2000 tokens read of 2000/);
  assert.match(markdown(compare(['a'], [e], { 'bfi-node': [cut()] })), /\| a \| bfi-node \| 2000 \| 1024 \| 0\.877583 \| 1\.000000 \|/);
});
