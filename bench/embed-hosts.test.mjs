// Run: node --test bench/embed-hosts.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

import { compare, markdown } from './embed-hosts.mjs';

const at = (angle) => [Math.cos(angle), Math.sin(angle)];
const engine = (tokens, angle = 0) => ({ ids: Array(tokens).fill(1), vector: at(angle) });
const response = (tokens, angle = 0, revision = 'r3', cut) => ({ data: [{ embedding: at(angle), cut_tokens: cut }], usage: { prompt_tokens: tokens }, bfi: { revision } });
const failures = (e, node, web = node) => compare(['a'], [e], { 'bfi-node': [node], 'bfi-web': [web] }).failures.join('; ');

test('hosts that read and embed what the Engine does pass', () => {
  assert.equal(failures(engine(1024), response(1024, 0.01)), '');
});

test('another vector, token count or revision is named with its host', () => {
  assert.match(failures(engine(9), response(9), response(9, 0.02)), /^a, bfi-web: cosine 0\.999800 with the Engine$/);
  assert.match(failures(engine(9), response(8), response(9)), /^a, bfi-node: 8 tokens read of 9$/);
  assert.match(failures(engine(9), response(9), response(9, 0, 'r2')), /^a, bfi-web: revision r2$/);
});

test('a cut text is held to the other host, and its distance from the whole text is only shown', () => {
  const e = engine(2000, 0.5);
  const cut = (angle) => response(1024, angle, 'r3', 976);
  assert.equal(failures(e, cut()), '');
  assert.match(failures(e, cut(), cut(0.02)), /cosine 0\.999800 with bfi-node/);
  assert.match(failures(e, cut(), response(1024)), /^a, bfi-web: cut_tokens undefined for 2000 tokens$/);
  assert.match(failures(e, response(2000)), /2000 tokens read of 2000/);
  assert.match(markdown(compare(['a'], [e], { 'bfi-node': [cut()] })), /\| a \| bfi-node \| 2000 \| 1024 \| 0\.877583 \| 1\.000000 \|/);
});
