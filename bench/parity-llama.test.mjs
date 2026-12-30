// Run: node --test bench/parity-llama.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { CANDIDATES } from './parity-verdict.mjs';
import { PORT, checkCandidates, checkCompletion, checkConverted, checkOwn, checkValues, decodeSteps, plainToken, readPrompt, referenceRun, referenceType, renderBoth, serverArgs, stepRequest } from './parity-llama.mjs';

test('a llama-server has the flags of its model before those of the configuration, and no others', () => {
  const plain = ['-m', 'm.gguf', '--port', String(PORT), '-t', '4', '-c', '512', '-np', '1', '--no-warmup', '--alias', 'a'];
  const o = { threads: 4, context: 512 };
  for (const none of [o, { ...o, llamaArgs: [] }]) assert.deepEqual(serverArgs(none, 'm.gguf', 'a', ['-fa', 'off']), [...plain, '-fa', 'off']);
  assert.deepEqual(serverArgs({ ...o, llamaArgs: ['--no-repack'] }, 'm.gguf', 'a', ['-fa', 'off']), [...plain, '--no-repack', '-fa', 'off']);
});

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
      return { truncated: false, tokens_evaluated: body.prompt.length, tokens_predicted: 1, completion_probabilities: [{ top_logprobs: [{ id: 50 + prompts.length, logprob: -0.1 }, { id: 9, logprob: -3 }] }] };
    };
    const steps = await decodeSteps({ prompt: [1, 2], sampled: 5 }, 3, forced, send);
    return { prompts, ids: steps.map((s) => s.id) };
  };
  assert.deepEqual(await decode([7, 8, 9]), { prompts: [[1, 2], [1, 2, 7], [1, 2, 7, 8]], ids: [7, 8, 9] });
  assert.deepEqual(await decode(), { prompts: [[1, 2], [1, 2, 51], [1, 2, 51, 52]], ids: [51, 52, 53] });
});

test('regression: a step on a cut prompt, or on fewer tokens than sent, is an error', async () => {
  const whole = { truncated: false, tokens_evaluated: 9, tokens_predicted: 1 };
  checkCompletion(whole, 9, 0);
  for (const change of [{ truncated: true }, { truncated: undefined }, { tokens_evaluated: 8 }, { tokens_predicted: 0 }]) {
    assert.throws(() => checkCompletion({ ...whole, ...change }, 9, 3), /\/completion at step 3 read \d of 9 tokens and made \d/);
  }
  const cut = async () => ({ ...whole, truncated: true, completion_probabilities: [{ top_logprobs: [{ id: 1, logprob: -1 }] }] });
  await assert.rejects(decodeSteps({ prompt: Array(9).fill(1), sampled: 5 }, 1, undefined, cut), /truncated: true/);
});

test('regression: a server on the port that was not started for this run is an error', () => {
  checkOwn({ model_alias: 'parity-1' }, 'parity-1');
  assert.throws(() => checkOwn({ model_alias: 'llama.gguf' }, 'parity-1'), /port \d+ is another server's \(model llama\.gguf\)/);
  assert.throws(() => checkOwn({}, 'parity-1'), /model unknown/);
});

test('a prompt shorter in this model than its purpose needs is an error', async () => {
  const send = async (path, { content }) => ({ tokens: content.split(' ').map((_, id) => ({ id })) });
  assert.deepEqual((await readPrompt({ name: 'long', text: 'a b c', minTokens: 3 }, send)).prompt, [0, 1, 2]);
  await assert.rejects(readPrompt({ name: 'long', text: 'a b', minTokens: 3 }, send), /prompt long has 2 tokens in this model, 3 needed/);
});

test('the reference is F32 when that fits, else F16, else an error', () => {
  // regression: the size came from the file's, at 4 bits a weight or more, so a file of 2 bits a
  // weight got an F32 reference larger than the memory, and llama-server died.
  assert.equal(referenceType(200, 800), 'F32');
  assert.equal(referenceType(200, 799), 'F16');
  assert.equal(referenceType(200, 400), 'F16');
  assert.throws(() => referenceType(200, 399), /no float reference fits: 400 bytes needed, 399 free/);
});

test('a chat is rendered with thinking on and off', async () => {
  const send = async (path, body) => ({ prompt: `${path} ${body.messages[0]} ${body.chat_template_kwargs.enable_thinking}` });
  assert.deepEqual(await renderBoth(['hi'], send), { 'thinking on': '/apply-template hi true', 'thinking off': '/apply-template hi false' });
});

test('regression: requests do not go through fetch, which gives up after 5 minutes', async () => {
  const server = createServer((req, res) => req.on('data', () => {}).on('end', () => res.end(JSON.stringify({ prompt: req.url }))));
  await new Promise((resolve, reject) => server.on('error', reject).listen(PORT, '127.0.0.1', resolve));
  const { fetch } = globalThis;
  globalThis.fetch = () => assert.fail('fetch was called');
  try {
    assert.equal((await renderBoth(['hi']))['thinking on'], '/apply-template');
  } finally {
    globalThis.fetch = fetch;
    server.closeAllConnections();
    server.close();
  }
});

test('every quantized tensor must be the reference type, the rest may be anything', () => {
  const source = { 'a.weight': 'Q4_K', 'b.weight': 'Q6_K', 'norm.weight': 'F32' };
  checkConverted(source, { 'a.weight': 'F16', 'b.weight': 'F16', 'norm.weight': 'F32' }, 'F16');
  assert.throws(() => checkConverted(source, { 'a.weight': 'F32', 'b.weight': 'Q6_K' }, 'F32'), /1 of 2 quantized tensors are not F32 in the reference: b\.weight is Q6_K/);
  assert.throws(() => checkConverted(source, { 'a.weight': 'F32' }, 'F32'), /b\.weight is missing/);
  assert.throws(() => checkConverted({ 'norm.weight': 'F32' }, {}, 'F32'), /no quantized tensor/);
});

test('regression: a reference with other values in its tensors is refused, whatever its types say', () => {
  const source = { 'a.weight': [0, -2, 1] };
  checkValues(source, { 'a.weight': [0, -2 - 1e-6, 1] }, 1e-6);
  assert.throws(() => checkValues(source, { 'a.weight': [0, -2, 1.01] }, 2 ** -11), /a\.weight is 1 in the model and 1\.01 in the reference \(sampled element 2\)/);
  assert.throws(() => checkValues(source, {}, 1e-6), /a\.weight is 0 in the model and undefined/);
  assert.throws(() => checkValues(source, { 'a.weight': [0, null, 1] }, 1e-6), /sampled element 1/);
  assert.throws(() => checkValues({ 'a.weight': [0, 0] }, { 'a.weight': [0, 0] }, 1e-6), /all zeros/);
});

test('a step with fewer log-probs than are compared is an error', () => {
  const steps = (n) => [{ id: 0, top: Array.from({ length: CANDIDATES }, (_, id) => ({ id, logprob: id < n ? -id - 1 : -3.4e38 })) }];
  checkCandidates(steps(CANDIDATES));
  assert.throws(() => checkCandidates(steps(CANDIDATES - 1)), /only 9 measured log-probs at step 0, 10 needed/);
});

/** referenceRun on a tiny file with stand-in tools; `converted` is what the reference holds. */
async function referenceWith({ quantizeCode = 0, converted = 'F32', values = [1, 2], decode = async () => ['steps'] }) {
  const dir = mkdtempSync(join(tmpdir(), 'parity-llama-test-'));
  const [gguf, file] = [join(dir, 'model.gguf'), join(dir, 'reference.gguf')];
  writeFileSync(gguf, 'quantized');
  const calls = [];
  const run = async (exe, args) => {
    calls.push([exe, ...args]);
    if (args.includes('--weights')) return { code: 0, err: '', out: '2' };
    if (args.includes('--tensor-types')) return { code: 0, err: '', out: JSON.stringify({ 'a.weight': args[0] === file ? converted : 'Q8_0' }) };
    if (args.includes('--tensor-values')) return { code: 0, err: '', out: JSON.stringify({ [args[2]]: args[0] === file ? values : [1, 2] }) };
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
  assert.deepEqual(r.calls[1].slice(0, 2), [join('rel', 'llama-quantize'), '--allow-requantize']);
  assert.deepEqual(r.calls[1].slice(3), [r.file, 'F32', '2']);
  assert.deepEqual([existed, r.left], [true, false]);
});

test('regression: referenceRun leaves no file behind when a step of it fails', async () => {
  const failures = [
    [{ quantizeCode: 1 }, /llama-quantize to F32 exited 1: disk full/],
    [{ converted: 'Q8_0' }, /1 of 1 quantized tensors are not F32/],
    [{ values: [1, 3] }, /a\.weight is 2 in the model and 3 in the reference/],
    [{ decode: async () => { throw new Error('server died'); } }, /server died/],
  ];
  for (const [how, message] of failures) {
    const r = await referenceWith(how);
    assert.match(r.error.message, message);
    assert.equal(r.left, false, message.source);
  }
});
