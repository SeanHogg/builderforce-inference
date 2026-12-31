// `BfiEngine.expertSizes`: the real addon over the toy, and what index.js makes of each answer.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { BfiEngine, need, options } from './addon.mjs';

const require = createRequire(import.meta.url);
const standIn = fileURLToPath(new URL('./stand-in-addon.cjs', import.meta.url));
const { sizes, sizedWith } = require(standIn);
const { BfiEngine: Answered } = require('../index.js').loadBfiNode(standIn);

test('a model without experts is null', options, async () => {
  assert.equal(await BfiEngine.expertSizes(need('BFI_TOY_GGUF')), null);
});

test('a file that is not there is an error that names it', options, async () => {
  await assert.rejects(BfiEngine.expertSizes('no such file.gguf'), { message: /^load_failed: .*\(modelPath no such file\.gguf\)/ });
});

test('the sizes arrive as they were sent, and a failure as an Error', options, async () => {
  const told = { architecture: 'qwen3moe', totalBytes: 40, memoryBytes: 44, tokenBytes: 2, minBudgetBytes: 3, stepBytes: 1, contextTokens: 5 };
  sizes.set('moe.gguf', ['done', JSON.stringify(told)]);
  sizes.set('bad.gguf', ['error', 'load_failed: bad']);
  assert.deepEqual(await Answered.expertSizes('moe.gguf'), told);
  await assert.rejects(Answered.expertSizes('bad.gguf'), { message: 'load_failed: bad' });
});

test('regression: the options of the load reach the addon, and none do without them', options, async () => {
  sizes.set('dense.gguf', ['done', 'null']);
  sizedWith.length = 0;
  await Answered.expertSizes('dense.gguf');
  await Answered.expertSizes('dense.gguf', { kvDtype: 'q8_0' });
  assert.deepEqual(sizedWith, [null, '{"kvDtype":"q8_0"}']);
});

test('regression: the addon takes the options, and refuses what the load refuses', options, async () => {
  const toy = need('BFI_TOY_GGUF');
  assert.equal(await BfiEngine.expertSizes(toy, { kvDtype: 'q8_0' }), null);
  await assert.rejects(BfiEngine.expertSizes(toy, { expertMemory: 'lots' }), { message: /^load_failed: .*expertMemory/ });
});
