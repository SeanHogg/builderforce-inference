import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const standIn = fileURLToPath(new URL('./stand-in-addon.cjs', import.meta.url));
const { probes } = require(standIn);
const { BfiEngine } = require('../index.js').loadBfiNode(standIn);

test('regression: support() calls made during a probe share it, later ones probe again', async () => {
  const [a, b, c] = [BfiEngine.support(), BfiEngine.support(), BfiEngine.support()];
  assert.equal(probes.length, 1);
  probes[0].resolve('{"backends":{}}');
  const records = await Promise.all([a, b, c]);
  assert.deepEqual(records, [{ backends: {} }, { backends: {} }, { backends: {} }]);
  assert.notEqual(records[0], records[1], 'a caller may change its record');

  const failing = [BfiEngine.support(), BfiEngine.support()];
  assert.equal(probes.length, 2);
  probes[1].reject(new Error('no'));
  for (const call of failing) await assert.rejects(call, { message: 'no' });

  const after = BfiEngine.support();
  assert.equal(probes.length, 3, 'a failed probe is not kept');
  probes[2].resolve('{}');
  assert.deepEqual(await after, {});
});
