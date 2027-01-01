// `BfiEngine.fit`: what index.js makes of each answer of the addon (the stand-in).
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const standIn = fileURLToPath(new URL('./stand-in-addon.cjs', import.meta.url));
const { fits, fitWith } = require(standIn);
const { BfiEngine } = require('../index.js').loadBfiNode(standIn);

test('the report arrives as it was sent, and a failure as an Error', async () => {
  const told = {
    device: 'cpu',
    architecture: 'qwen3',
    kvDtype: 'f32',
    fits: true,
    needBytes: 100,
    budgetBytes: 200,
    contextTokens: 4096,
    breakdown: { weightsBytes: 60, kvCacheBytes: 20, recurrentStateBytes: 0, workingSetBytes: 20, stepBytes: 0 },
    unknowns: [],
  };
  fits.set('dense.gguf', ['done', JSON.stringify(told)]);
  fits.set('bad.gguf', ['error', 'load_failed: bad']);
  assert.deepEqual(await BfiEngine.fit('dense.gguf'), told);
  await assert.rejects(BfiEngine.fit('bad.gguf'), { message: 'load_failed: bad' });
});

test('the options of the load reach the addon, and none do without them', async () => {
  fits.set('moe.gguf', ['done', '{}']);
  fitWith.length = 0;
  await BfiEngine.fit('moe.gguf');
  await BfiEngine.fit('moe.gguf', { kvDtype: 'q8_0', loraAdapter: { dir: '/models/a1' }, expertMemory: '10GiB' });
  assert.deepEqual(fitWith, [null, '{"kvDtype":"q8_0","loraAdapter":{"dir":"/models/a1"},"expertMemory":"10GiB"}']);
});
