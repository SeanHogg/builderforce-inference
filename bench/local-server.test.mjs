// Run: node --test bench/local-server.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';

import { REQUEST_LIMIT_MS, postJson } from './local-server.mjs';

/** `fn(port)` against a server that answers with `handler(body, response)`. */
async function withServer(handler, fn) {
  const server = createServer((req, res) => {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => handler(body, res));
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  try {
    return await fn(server.address().port);
  } finally {
    server.closeAllConnections();
    server.close();
  }
}

test('postJson sends JSON and parses the answer, multi-byte text included', async () => {
  const answer = await withServer((body, res) => res.end(body), (port) => postJson(port, '/x', { text: '東京 🌊' }));
  assert.deepEqual(answer, { text: '東京 🌊' });
});

test('postJson names the path of an HTTP error and of an answer that is no JSON', async () => {
  await withServer((_, res) => res.writeHead(500).end('out of memory'), (port) => assert.rejects(postJson(port, '/completion', {}), /\/completion: HTTP 500 out of memory/));
  await withServer((_, res) => res.end('<html>'), (port) => assert.rejects(postJson(port, '/x', {}), /^Error: \/x: /));
});

test('regression: a slow answer is waited for up to a limit of our own, above the 5 minutes of fetch', async () => {
  assert.ok(REQUEST_LIMIT_MS > 300_000);
  const slow = (_, res) => setTimeout(() => res.end('{}'), 100);
  assert.deepEqual(await withServer(slow, (port) => postJson(port, '/x', {}, 5000)), {});
  await withServer(() => {}, (port) => assert.rejects(postJson(port, '/completion', {}, 50), /\/completion: no answer within 0\.05 s/));
});

test('a server that dies is an error', async () => {
  await withServer((_, res) => res.destroy(), (port) => assert.rejects(postJson(port, '/x', {}), /socket hang up|ECONNRESET/));
});
