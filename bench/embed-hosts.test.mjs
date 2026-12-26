// Run: node --test bench/embed-hosts.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

import { compare, markdown } from './embed-hosts.mjs';
import { checkEmbedResponse } from '../scripts/embed-recipe.mjs';

test('general responses match the advertised host recipe while Qwen keeps its own revision', () => {
  const recipe = revision => ({ revision, pooling: 'last-token', normalised: true });
  for (const [host, current, other, qwen] of [['bfi-node', 'r4', 'r4-web', 'r3'], ['bfi-web', 'r4-web', 'r4', 'r3-web']]) {
    const check = (advertised, returned) => checkEmbedResponse(host, {
      embedding: recipe(advertised), embeddingModels: { 'qwen3-embedding-0.6b': recipe(qwen) },
    }, 'a', JSON.stringify({
      bfi: { dimensions: 1, ...recipe(returned) }, data: [{ embedding: [1] }], usage: { prompt_tokens: 1, total_tokens: 1 },
    }));
    check(current, current);
    for (const wrong of ['r2', other, qwen]) {
      assert.throws(() => check(wrong, wrong), /support\(\).embedding/);
      assert.throws(() => check(current, wrong), /bfi/);
    }
  }
});

const at = (angle) => [Math.cos(angle), Math.sin(angle)];
const engine = (tokens) => ({ ids: Array(tokens).fill(1), vector: at(0) });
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

test("regression: a cut Engine row counts as the whole text", () => {
  // regression: an Engine that cuts too made a host's cut_tokens look wrong.
  const e = { ...engine(1024), cut_tokens: 976 };
  assert.equal(failures(e, response(1024, 0, 'r3', 976)), '');
  assert.match(failures(e, response(1024)), /cut_tokens undefined for 2000 tokens/);
});

test('regression: a cut text is held to the Engine at the same cut', () => {
  // regression: a cut vector was held to bfi-node's own, so a wrong one of bfi-node passed.
  const e = { ...engine(1024), cut_tokens: 976 };
  const cut = (angle) => response(1024, angle, 'r3', 976);
  assert.equal(failures(e, cut()), '');
  assert.match(failures(e, cut(0.02)), /^a, bfi-node: cosine 0\.999800 with the Engine$/);
  const web = both(e, cut(), cut(0.02));
  assert.deepEqual([web.failures, web.webVectors], [[], ['a, bfi-web: cosine 0.999800 with the Engine']]);
  assert.match(markdown(web), /bfi-web's vectors within 0\.9999 .*Least cosine: 0\.999800\./);
  assert.match(failures(e, cut(), response(1024)), /^a, bfi-web: cut_tokens undefined for 2000 tokens$/);
  assert.match(failures(e, response(2000)), /2000 tokens read of 2000/);
  const node = markdown(compare(['a'], [e], { 'bfi-node': [cut(0.02)] }));
  assert.match(node, /bfi-node's least cosine: 0\.999800\./);
  assert.match(node, /\| a \| bfi-node \| 2000 \| 1024 \| 0\.999800 \|/);
});

test('regression: invalid host vectors fail even when web drift has its own verdict', () => {
  for (const vector of [null, [], [1], [1, 0, 0], [0, 0], [2, 0], [NaN, 1], [null, 1]]) {
    const bad = response(9);
    bad.data[0].embedding = vector;
    const result = both(engine(9), bad);
    for (const host of ['bfi-node', 'bfi-web']) assert.ok(result.failures.includes(`a, ${host}: invalid embedding vector`));
    assert.match(markdown(result), /\*\*NOT MET\*\*/);
  }
});
