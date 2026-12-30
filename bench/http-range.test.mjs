// Run: node --test bench/http-range.test.mjs
import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { Worker } from 'node:worker_threads';

import { publishedFile } from './http-range.mjs';

const FILE = Buffer.from('0123456789abcdef');
const HASH = 'a'.repeat(64);
const NO_WAIT = [0, 0];
let server;
let base;

before(async () => {
  server = new Worker(new URL('./http-range-server.mjs', import.meta.url), { workerData: { file: FILE, sha256: HASH } });
  const [port] = await once(server, 'message');
  base = `http://127.0.0.1:${port}/resolve`;
});
after(() => server.terminate());

const open = (kind) => publishedFile(`${base}/${kind}`, HASH, NO_WAIT);

test('a published file has its size and gives exactly the bytes asked for, through the redirect', () => {
  const { size, read } = open('good');
  assert.equal(size, FILE.length);
  assert.equal(read(0, 4).toString(), '0123');
  assert.equal(read(10, 6).toString(), 'abcdef', 'to the last byte');
});

test('a file that is not the pinned one, or not there, is refused before any of it is read', () => {
  assert.throws(() => publishedFile(`${base}/good`, 'b'.repeat(64), NO_WAIT), /has SHA256 a{64}, not b{64}/);
  assert.throws(() => open('missing'), /404/);
});

test('a server that ignores Range is refused, however much it sends', () => {
  assert.throws(() => open('ignores-range').read(0, 4), /HTTP 200 for bytes 0-3, not a part/);
  assert.throws(() => open('ignores-range-large').read(0, 4), /sent more than the 4 bytes asked for/);
});

test('another part than the one asked for, or fewer bytes of it, is refused', () => {
  assert.throws(() => open('another-range').read(0, 4), /4 bytes \(bytes 1-4\/16\) for bytes 0-3\/16/);
  assert.throws(() => open('fewer-bytes').read(0, 4), /3 bytes \(bytes 0-3\/16\) for bytes 0-3\/16/);
});

test('a refused part fails at once; a connection cut off is tried again, a limited number of times', () => {
  const patient = publishedFile(`${base}/refuses-parts`, HASH, [600]);
  assert.throws(() => patient.read(0, 4), /403/);
  assert.equal(open('cut-off-once').read(0, 4).toString(), '0123');
  assert.throws(() => open('always-cut-off').read(0, 4), /curl: \(18\)/);
});
