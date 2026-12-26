// Run: node --test bench/embed-both.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

import { bothEngines } from './embed-both.mjs';

test("llama.cpp is given the composed texts and bfi's cuts, bfi the texts as they are", async () => {
  const texts = ['cafe\u0301', 'a long text'];
  const calls = [];
  const engines = {
    bfi: async (o, gguf, given) => { calls.push(['bfi', o, gguf, given]); return [{ cut_tokens: 0 }, { cut_tokens: 7 }]; },
    llama: async (o, gguf, given, cuts) => { calls.push(['llama', o, gguf, given, cuts]); return ['of llama']; },
  };
  const o = { threads: 2 };
  const rows = await bothEngines(o, 'm.gguf', texts, engines);
  assert.deepEqual(calls, [
    ['bfi', o, 'm.gguf', texts],
    ['llama', o, 'm.gguf', ['caf\u00e9', 'a long text'], [0, 7]],
  ]);
  assert.deepEqual(Object.keys(rows), ['llama.cpp', 'bfi']);
  assert.deepEqual(rows['llama.cpp'], ['of llama']);
});
