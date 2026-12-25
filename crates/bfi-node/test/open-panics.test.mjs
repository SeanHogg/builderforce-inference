import assert from 'node:assert/strict';
import test from 'node:test';
import { BfiEngine, hooks, options } from './addon.mjs';

test('regression: a driver that panics while opening settles create and turns the GPU off', options, async () => {
  assert.equal((await BfiEngine.support()).backends.webgpu.supported, true);
  hooks.testPanicOnOpen();
  const refused = { message: /^webgpu_unavailable: opening the GPU device panicked: / };
  for (let again = 0; again < 2; again++) {
    await assert.rejects(BfiEngine.create({ backend: 'webgpu' }), refused);
    const { webgpu } = (await BfiEngine.support()).backends;
    assert.equal(webgpu.supported, false);
    assert.match(webgpu.reason, /panicked/);
  }
  const cpu = await BfiEngine.create({ backend: 'auto' });
  assert.equal(cpu.backend, 'cpu');
  cpu.dispose();
});
