import assert from 'node:assert/strict';
import { createReadStream, statSync } from 'node:fs';
import { Readable } from 'node:stream';
import test from 'node:test';
import { BfiEngine, load, options, request } from './addon.mjs';

const packed = process.env.BFI_TOY_Q4_0_GGUF;
const loadPacked = (engine) => engine.load(Readable.toWeb(createReadStream(packed)), statSync(packed).size);

test('regression: engine.backend is where the loaded model runs', options, async () => {
  const engine = await BfiEngine.create({ backend: 'auto' });
  assert.equal(engine.backend, 'webgpu');

  const info = await loadPacked(engine);
  assert.equal(info.backend, 'cpu');
  assert.equal(info.fallback.code, 'unsupported_type');
  assert.match(info.fallback.detail, /Q4_0/);
  assert.equal(engine.backend, 'cpu');
  await engine.chat(request(4), () => {});

  assert.equal((await load(engine)).fallback, undefined);
  assert.equal(engine.backend, 'webgpu');

  await loadPacked(engine);
  engine.unload();
  assert.equal(engine.backend, 'webgpu');
  engine.dispose();
});

test('regression: webgpu never falls back', options, async () => {
  const engine = await BfiEngine.create({ backend: 'webgpu' });
  await assert.rejects(loadPacked(engine), { message: /^unsupported_type: / });
  assert.equal(engine.backend, 'webgpu');
  engine.dispose();
});
