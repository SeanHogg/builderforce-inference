import assert from 'node:assert/strict';
import test from 'node:test';
import { BfiEngine, hooks, load, options, request } from './addon.mjs';

const unavailable = { message: /^webgpu_unavailable: / };

test('regression: a command the engine drops unanswered rejects', options, async () => {
  const engine = await BfiEngine.create({ backend: 'cpu' });
  const calls = {
    chat: () => engine.chat(request(4), () => {}),
    embed: () => engine.embed(JSON.stringify({ input: 'hi' })),
    load: () => load(engine),
  };
  for (const [name, call] of Object.entries(calls)) {
    hooks.testDropCommand();
    await assert.rejects(call(), { message: 'engine_error: the engine ended without answering' }, name);
  }
  engine.dispose();
  // A call that throws is answered by its throw alone: a second, unhandled rejection would
  // end this process.
  await assert.rejects(load(engine), { message: /^engine_error: the engine was disposed/ });
  await new Promise((resolve) => setTimeout(resolve, 100));
});

test('regression: a device lost under a turn is webgpu_unavailable, then and after', options, async () => {
  const engine = await BfiEngine.create({ backend: 'webgpu' });
  assert.equal(engine.backend, 'webgpu');
  await load(engine);
  const idle = await BfiEngine.create({ backend: 'webgpu' });
  await engine.chat(request(4), () => {});

  // A first chunk may wait for a whole character, so a timer loses it too.
  const timer = setTimeout(hooks.testLoseDevice, 500);
  let lost = false;
  const turn = engine.chat(request(3000), () => {
    if (!lost) hooks.testLoseDevice();
    lost = true;
  });
  await assert.rejects(turn, unavailable);
  clearTimeout(timer);

  for (let again = 0; again < 2; again++) {
    await assert.rejects(engine.chat(request(4), () => {}), unavailable);
    await assert.rejects(load(engine), unavailable);
    await assert.rejects(load(idle), unavailable);
    await assert.rejects(BfiEngine.create({ backend: 'webgpu' }), unavailable);
  }
  const support = await BfiEngine.support();
  assert.equal(support.backends.webgpu.supported, false);
  assert.match(support.backends.webgpu.reason, /the GPU device was lost/);
  engine.dispose();
  idle.dispose();

  const cpu = await BfiEngine.create({ backend: 'auto' });
  assert.equal(cpu.backend, 'cpu');
  assert.equal((await load(cpu)).fallback.code, 'gpu_unavailable');
  await cpu.chat(request(4), () => {});
  cpu.dispose();
});
