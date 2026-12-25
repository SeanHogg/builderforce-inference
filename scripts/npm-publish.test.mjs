import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  isPublished, isNotFound, tagName, missingFiles, expandPlatformGlobs,
  missingFromPack, stray_gitignores, publishArgs,
} from './npm-publish.mjs';

test('isPublished: exact version match only', () => {
  assert.equal(isPublished('2026.12.23\n', '2026.12.23'), true);
  assert.equal(isPublished('', '2026.12.23'), false);
  assert.equal(isPublished(undefined, '2026.12.23'), false);
  assert.equal(isPublished('2026.12.22', '2026.12.23'), false);
});

test('isNotFound: npm 404 spellings only', () => {
  assert.equal(isNotFound('npm error code E404'), true);
  assert.equal(isNotFound('npm ERR! 404 Not Found - GET https://registry.npmjs.org/@x%2fy'), true);
  assert.equal(isNotFound("'@seanhogg/x@1' is not in this registry."), true);
  assert.equal(isNotFound('npm error code ECONNRESET'), false);
  assert.equal(isNotFound('npm error code E401'), false);
  assert.equal(isNotFound(undefined), false);
});

test('tagName: prefix + version', () => {
  assert.equal(tagName('bfi-node-v', '2026.12.23'), 'bfi-node-v2026.12.23');
  assert.equal(tagName('bfi-web-v', '1.0.0'), 'bfi-web-v1.0.0');
  assert.throws(() => tagName('', '1.0.0'));
  assert.throws(() => tagName('bfi-web-v', ''));
});

test('expandPlatformGlobs: globs per platform, literals untouched', () => {
  assert.deepEqual(
    expandPlatformGlobs(['index.js', 'bfi_node.*.node'], ['a', 'b']),
    ['index.js', 'bfi_node.a.node', 'bfi_node.b.node'],
  );
});

test('missingFiles: lists absent paths', () => {
  const present = new Set(['pkg/a.js']);
  assert.deepEqual(missingFiles(['pkg/a.js', 'pkg/b.wasm'], (f) => present.has(f)), ['pkg/b.wasm']);
});

test('missingFromPack: exact files and directory entries', () => {
  const packed = ['pkg/a.js', 'pkg-threads/snippets/x/y.js'];
  assert.deepEqual(missingFromPack(['pkg/a.js', 'pkg-threads/snippets', 'pkg/b.wasm'], packed), ['pkg/b.wasm']);
  assert.deepEqual(missingFromPack(['pkg-threads/snippets'], ['pkg-threads/snippetsX/a.js']), ['pkg-threads/snippets']);
});

test('stray_gitignores: one per output directory', () => {
  assert.deepEqual(stray_gitignores(['pkg/a.js', 'pkg/b.js', 'pkg-threads/c.js', 'README.md']), [
    'pkg/.gitignore', 'pkg-threads/.gitignore',
  ]);
});

test('publishArgs: provenance unless NPM_PROVENANCE=false', () => {
  assert.ok(publishArgs({}).includes('--provenance'));
  assert.ok(!publishArgs({ NPM_PROVENANCE: 'false' }).includes('--provenance'));
});

test('regression: platforms.json matches the bfi-node.yml build matrix', () => {
  const listed = JSON.parse(readFileSync(new URL('../crates/bfi-node/platforms.json', import.meta.url), 'utf8')).platforms;
  const yml = readFileSync(new URL('../.github/workflows/bfi-node.yml', import.meta.url), 'utf8');
  const matrix = [...yml.matchAll(/^\s+platform:\s*(\S+)\s*$/gm)].map((m) => m[1]);
  assert.deepEqual([...matrix].sort(), [...listed].sort());
});
