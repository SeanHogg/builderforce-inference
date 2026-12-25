import { test } from 'node:test';
import assert from 'node:assert/strict';
import { isPublished, tagName, missingFiles } from './npm-publish.mjs';

test('isPublished: exact version match only', () => {
  assert.equal(isPublished('2026.12.23\n', '2026.12.23'), true);
  assert.equal(isPublished('', '2026.12.23'), false);
  assert.equal(isPublished(undefined, '2026.12.23'), false);
  assert.equal(isPublished('2026.12.22', '2026.12.23'), false);
});

test('tagName: prefix + version', () => {
  assert.equal(tagName('bfi-node-v', '2026.12.23'), 'bfi-node-v2026.12.23');
  assert.equal(tagName('bfi-web-v', '1.0.0'), 'bfi-web-v1.0.0');
  assert.throws(() => tagName('', '1.0.0'));
  assert.throws(() => tagName('bfi-web-v', ''));
});

test('missingFiles: lists absent literal paths, ignores globs', () => {
  const present = new Set(['pkg/a.js']);
  const out = missingFiles(['pkg/a.js', 'pkg/b.wasm', 'bfi_node.*.node'], (f) => present.has(f));
  assert.deepEqual(out, ['pkg/b.wasm']);
});
