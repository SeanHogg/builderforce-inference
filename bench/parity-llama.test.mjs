// Run: node --test bench/parity-llama.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { checkConverted, decodeSteps, plainToken, referenceRun, referenceType, stepRequest } from './parity-llama.mjs';

test('regression: the sampled token is a plain ASCII word, never partial UTF-8 or an end token', () => {
  // regression: a sampled token that is incomplete UTF-8 made llama-server leave
  // completion_probabilities out, and a correct engine was reported as an ERROR.
  const word = { id: 5, piece: ' is' };
  const unfit = [{ id: 6, piece: [0xe2, 0x96] }, { id: 7, piece: '</s>' }, { id: 8, piece: '<|end|>' }, { id: 9, piece: 'é' }, { id: 10, piece: '' }];
  assert.equal(plainToken([{ id: 1, piece: '<s>' }, { id: 4, piece: 'The' }, word, ...unfit]), 5);
  assert.throws(() => plainToken(unfit), /no plain ASCII word token/);
});

test('a step biases only the sampler, to the plain token, and bans no end token', () => {
  const body = stepRequest([1, 2], 5);
  assert.deepEqual(body.logit_bias, [[5, 1e9]]);
  assert.deepEqual([body.prompt, body.n_predict], [[1, 2], 1]);
  assert.equal('ignore_eos' in body, false);
  assert.equal('post_sampling_probs' in body, false, 'the reported log-probs stay raw');
});

test('regression: forced decoding feeds the forced ids, free decoding the most likely ones', async () => {
  const decode = async (forced) => {
    const prompts = [];
    const send = async (_, body) => {
      prompts.push(body.prompt);
      return { completion_probabilities: [{ top_logprobs: [{ id: 50 + prompts.length, logprob: -0.1 }, { id: 9, logprob: -3 }] }] };
    };
    const steps = await decodeSteps({ prompt: [1, 2], sampled: 5 }, 3, forced, send);
    return { prompts, ids: steps.map((s) => s.id) };
  };
  assert.deepEqual(await decode([7, 8, 9]), { prompts: [[1, 2], [1, 2, 7], [1, 2, 7, 8]], ids: [7, 8, 9] });
  assert.deepEqual(await decode(), { prompts: [[1, 2], [1, 2, 51], [1, 2, 51, 52]], ids: [51, 52, 53] });
});

test('the reference is F32 when that fits, else F16, else an error', () => {
  assert.equal(referenceType(100, 800), 'F32');
  assert.equal(referenceType(100, 799), 'F16');
  assert.equal(referenceType(100, 400), 'F16');
  assert.throws(() => referenceType(100, 399), /no float reference fits: up to 400 bytes needed, 399 free/);
});

test('every quantized tensor must be the reference type, the rest may be anything', () => {
  const source = { 'a.weight': 'Q4_K', 'b.weight': 'Q6_K', 'norm.weight': 'F32' };
  checkConverted(source, { 'a.weight': 'F16', 'b.weight': 'F16', 'norm.weight': 'F32' }, 'F16');
  assert.throws(() => checkConverted(source, { 'a.weight': 'F32', 'b.weight': 'Q6_K' }, 'F32'), /1 of 2 quantized tensors are not F32 in the reference: b\.weight is Q6_K/);
  assert.throws(() => checkConverted(source, { 'a.weight': 'F32' }, 'F32'), /b\.weight is missing/);
  assert.throws(() => checkConverted({ 'norm.weight': 'F32' }, {}, 'F32'), /no quantized tensor/);
});

/** referenceRun on a tiny file with stand-in tools; `converted` is what the reference holds. */
async function referenceWith({ quantizeCode = 0, converted = 'F32', decode = async () => ['steps'] }) {
  const dir = mkdtempSync(join(tmpdir(), 'parity-llama-test-'));
  const [gguf, file] = [join(dir, 'model.gguf'), join(dir, 'reference.gguf')];
  writeFileSync(gguf, 'quantized');
  const calls = [];
  const run = async (exe, args) => {
    calls.push([exe, ...args]);
    if (args.includes('--tensor-types')) return { code: 0, err: '', out: JSON.stringify({ 'a.weight': args[0] === file ? converted : 'Q8_0' }) };
    writeFileSync(file, 'partly written');
    return { code: quantizeCode, err: 'disk full', out: '' };
  };
  try {
    const result = await referenceRun({ server: join('rel', 'llama-server'), bfi: 'greedy_ids', threads: 2, n: 1 }, gguf, {}, dir, { run, decode }).then((value) => ({ value }), (error) => ({ error }));
    return { ...result, calls, file, left: existsSync(file) };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test('referenceRun converts, checks and decodes the float file, then deletes it', async () => {
  let existed = false;
  const decode = async (_, path) => {
    existed = existsSync(path);
    return ['steps'];
  };
  const r = await referenceWith({ decode });
  assert.deepEqual(r.value, { type: 'F32', steps: ['steps'] });
  assert.deepEqual(r.calls[0].slice(0, 2), [join('rel', 'llama-quantize'), '--allow-requantize']);
  assert.deepEqual(r.calls[0].slice(3), [r.file, 'F32', '2']);
  assert.deepEqual([existed, r.left], [true, false]);
});

test('regression: referenceRun leaves no file behind when a step of it fails', async () => {
  const failures = [
    [{ quantizeCode: 1 }, /llama-quantize to F32 exited 1: disk full/],
    [{ converted: 'Q8_0' }, /1 of 1 quantized tensors are not F32/],
    [{ decode: async () => { throw new Error('server died'); } }, /server died/],
  ];
  for (const [how, message] of failures) {
    const r = await referenceWith(how);
    assert.match(r.error.message, message);
    assert.equal(r.left, false, message.source);
  }
});
