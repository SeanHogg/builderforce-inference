// Run: node --test bench/parity-llama.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

import { plainToken, referenceType, stepRequest } from './parity-llama.mjs';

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

test('the reference is F32 when that fits, else F16, else an error', () => {
  assert.equal(referenceType(100, 800), 'F32');
  assert.equal(referenceType(100, 799), 'F16');
  assert.equal(referenceType(100, 400), 'F16');
  assert.throws(() => referenceType(100, 399), /no float reference fits: up to 400 bytes needed, 399 free/);
});
