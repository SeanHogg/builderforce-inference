// The llama.cpp side of bench/arch-parity.mjs (COM-G042): start `llama-server` on a model,
// read its raw log-probabilities one step at a time, and do so again under each control
// configuration of bench/parity-verdict.mjs and on the float reference.
import { spawn } from 'node:child_process';
import { rmSync, statfsSync, statSync } from 'node:fs';
import { freemem } from 'node:os';
import { dirname, join } from 'node:path';

import { spawnCapture } from './engines-bench.mjs';
import { CONTROLS, N_PROBS } from './parity-verdict.mjs';

const PORT = 18080;
/** Room for the longest prompt in any of the tokenizers, plus the decoded tokens. */
const CONTEXT = 2048;

/**
 * What the reference's weights may be stored as, best first. `growth` bounds the float file's
 * size over the quantized one's, which has 4 bits per weight or more. F32 computes in f32
 * throughout; F16 rounds weights and matmul inputs to 11 bits, far finer than the 8 bits per
 * block (activations) whose effect the reference is there to leave out.
 */
export const REFERENCE_TYPES = [
  { type: 'F32', growth: 8 },
  { type: 'F16', growth: 4 },
];

/** The types greedy_ids names that hold a weight as a float. */
const FLOAT_TYPES = ['F32', 'F16', 'BF16'];

/** The best reference type of a GGUF of `bytes` that fits in `room` bytes. */
export function referenceType(bytes, room) {
  const fit = REFERENCE_TYPES.find((t) => bytes * t.growth <= room);
  if (!fit) throw new Error(`no float reference fits: up to ${bytes * REFERENCE_TYPES.at(-1).growth} bytes needed, ${room} free`);
  return fit.type;
}

/**
 * The last token of `tokens` (`/tokenize` with_pieces) that is a plain ASCII word. Such a token
 * is complete UTF-8 and no end-of-generation token (those are spelled with markup).
 */
export function plainToken(tokens) {
  const t = tokens.findLast(({ piece }) => typeof piece === 'string' && /^ ?[A-Za-z]+$/.test(piece));
  if (!t) throw new Error('the prompt has no plain ASCII word token to make llama-server sample');
  return t.id;
}

/**
 * The `/completion` body for one step after `ids`. The sampler is made to pick `sampled`: for a
 * token that is incomplete UTF-8 the server leaves completion_probabilities out. The bias acts
 * on the sampler's copy of the logits; without post_sampling_probs the reported ids and
 * log-probs come from the raw ones.
 */
export const stepRequest = (ids, sampled) => ({
  prompt: ids,
  n_predict: 1,
  n_probs: N_PROBS,
  temperature: 0,
  top_k: 1,
  samplers: ['top_k'],
  logit_bias: [[sampled, 1e9]],
  cache_prompt: true, // the ids so far stay in the KV cache: each step decodes one token
});

/** The step in a `/completion` response: its tokens by raw log-probability, best first. */
export function topOf(response, step) {
  const top = response.completion_probabilities?.[0]?.top_logprobs;
  if (!Array.isArray(top) || top.length === 0) throw new Error(`/completion gave no top_logprobs at step ${step} (n_probs)`);
  return top.map(({ id, logprob }) => ({ id, logprob }));
}

async function waitHealthy(exited, timeoutMs = 300_000) {
  const t0 = Date.now();
  let last = 'no response';
  while (Date.now() - t0 < timeoutMs) {
    if (exited.why) throw new Error(`llama-server ${exited.why} before it was healthy`);
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/health`);
      if (r.ok) return;
      last = `HTTP ${r.status}`;
    } catch (e) {
      last = e.message; // not listening yet (model loading); kept for the timeout error
    }
    await new Promise((res) => setTimeout(res, 500));
  }
  throw new Error(`llama-server not healthy after ${timeoutMs} ms (last: ${last})`);
}

async function post(path, body) {
  const r = await fetch(`http://127.0.0.1:${PORT}${path}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status} ${await r.text()}`);
  return r.json();
}

/** Run `fn` against a llama-server on `gguf` with `extra` flags; the server is gone afterwards. */
async function withServer(server, gguf, threads, extra, fn) {
  const args = ['-m', gguf, '--port', String(PORT), '-t', String(threads), '-c', String(CONTEXT), '-np', '1', '--no-warmup', ...extra];
  const proc = spawn(server, args, { stdio: ['ignore', 'inherit', 'inherit'] });
  const exited = { why: '' };
  const gone = new Promise((resolve) => {
    const done = (why) => {
      exited.why = why;
      resolve();
    };
    proc.on('exit', (code, signal) => done(`exited (${code ?? signal})`));
    proc.on('error', (e) => done(`did not start: ${e.message}`));
  });
  try {
    await waitHealthy(exited);
    return await fn();
  } finally {
    proc.kill('SIGKILL');
    await gone; // the next server binds the same port
  }
}

/** Decode `n` steps after `prompt`, feeding `forced` ids, or the most likely ones without it. `send` posts a request. */
export async function decodeSteps({ prompt, sampled }, n, forced, send = post) {
  const steps = [];
  const ids = [...prompt];
  for (let i = 0; i < n; i++) {
    const top = topOf(await send('/completion', stepRequest([...ids], sampled)), i);
    const id = forced ? forced[i] : top[0].id;
    steps.push({ id, top });
    ids.push(id);
  }
  return steps;
}

/** llama.cpp's ids of `text`, special tokens in it included, as `{ id, piece }`. */
const tokenize = async (text) => (await post('/tokenize', { content: text, add_special: true, parse_special: true, with_pieces: true })).tokens;

/** `prompt` (PROMPTS) as text and as this model's ids. */
async function readPrompt({ name, text, messages, minTokens = 1 }) {
  const rendered = messages ? (await post('/apply-template', { messages })).prompt : text;
  const ids = (await tokenize(rendered)).map((t) => t.id);
  if (ids.length < minTokens) throw new Error(`prompt ${name} has ${ids.length} tokens in this model, ${minTokens} needed`);
  return { name, text: rendered, prompt: ids };
}

/** Per prompt, its text, llama.cpp's ids of it and its raw-argmax greedy continuation with each step's top tokens. */
export const llamaRuns = (o, gguf, prompts) =>
  withServer(o.server, gguf, o.threads, [], async () => {
    const sampled = plainToken(await tokenize('The answer is'));
    const runs = [];
    for (const p of prompts) {
      const input = { ...(await readPrompt(p)), sampled };
      const steps = await decodeSteps(input, o.n);
      runs.push({ ...input, generated: steps.map((s) => s.id), steps });
    }
    return runs;
  });

/** The steps of every plain run's prompt on one server, teacher-forced on that run's ids. */
const forcedSteps = (o, gguf, args, llamas) =>
  withServer(o.server, gguf, o.threads, args, async () => {
    const all = [];
    for (const llama of llamas) all.push(await decodeSteps(llama, o.n, llama.generated));
    return all;
  });

/** Every control configuration over the plain runs' prompts: `{ name, steps }`, steps per prompt. */
export async function controlRuns(o, gguf, llamas) {
  const runs = [];
  for (const { name, args } of CONTROLS) runs.push({ name, steps: await forcedSteps(o, gguf, args, llamas) });
  return runs;
}

/** `{ tensor name: type name }` of a GGUF, read from its header by greedy_ids. */
async function tensorTypes(o, gguf, run) {
  const r = await run(o.bfi, [gguf, '--tensor-types']);
  if (r.code !== 0) throw new Error(`greedy_ids --tensor-types exited ${r.code}: ${r.err.trim().slice(-400)}`);
  return JSON.parse(r.out.trim().split('\n').pop());
}

/** Throw unless every quantized tensor of `source` is stored as `type` in `converted`. */
export function checkConverted(source, converted, type) {
  const quantized = Object.keys(source).filter((name) => !FLOAT_TYPES.includes(source[name]));
  if (!quantized.length) throw new Error('the model has no quantized tensor: a float reference would be the model itself');
  const wrong = quantized.filter((name) => converted[name] !== type);
  if (wrong.length) throw new Error(`${wrong.length} of ${quantized.length} quantized tensors are not ${type} in the reference: ${wrong[0]} is ${converted[wrong[0]] ?? 'missing'}`);
}

/** llama.cpp on the float file at `file`, KV cache in f32 too. */
const floatSteps = (o, file, llamas) => forcedSteps(o, file, ['-ctk', 'f32', '-ctv', 'f32'], llamas);

/**
 * The reference: `gguf` converted to float by the release's llama-quantize into `dir` (deleted
 * afterwards), checked, and run by llama.cpp on every plain run's prompt: `{ type, steps }`,
 * steps per prompt. `run` and `decode` are what executes the tools.
 */
export async function referenceRun(o, gguf, llamas, dir, { run = spawnCapture, decode = floatSteps } = {}) {
  const { bavail, bsize } = statfsSync(dir);
  const type = referenceType(statSync(gguf).size, Math.min(freemem(), bavail * bsize));
  const file = join(dir, 'reference.gguf');
  try {
    const r = await run(join(dirname(o.server), 'llama-quantize'), ['--allow-requantize', gguf, file, type, String(o.threads)]);
    if (r.code !== 0) throw new Error(`llama-quantize to ${type} exited ${r.code}: ${r.err.trim().slice(-400)}`);
    checkConverted(await tensorTypes(o, gguf, run), await tensorTypes(o, file, run), type);
    return { type, steps: await decode(o, file, llamas) };
  } finally {
    rmSync(file, { force: true });
  }
}
