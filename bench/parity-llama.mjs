// The llama.cpp side of bench/arch-parity.mjs (COM-G042): start `llama-server` on a model,
// read its raw log-probabilities one step at a time, and do so again under each control
// configuration of bench/parity-verdict.mjs and on the float reference.
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { rmSync, statfsSync } from 'node:fs';
import { freemem } from 'node:os';
import { dirname, join } from 'node:path';

import { spawnCapture } from './engines-bench.mjs';
import { postJson } from './local-server.mjs';
import { CANDIDATES, CONTROLS, N_PROBS, candidatesOf } from './parity-verdict.mjs';

export const PORT = 18080;

/**
 * What the reference's weights may be stored as, best first, at `bytes` each. F32 computes in f32
 * throughout; F16 rounds weights and matmul inputs to 11 bits, far finer than the 8 bits per
 * block (activations) whose effect the reference is there to leave out. `precision` is how far a
 * stored weight may be from the quantized one's value, over the tensor's largest.
 */
export const REFERENCE_TYPES = [
  { type: 'F32', bytes: 4, precision: 1e-6 },
  { type: 'F16', bytes: 2, precision: 2 ** -11 },
];

/** The types greedy_ids names that hold a weight as a float. */
const FLOAT_TYPES = ['F32', 'F16', 'BF16'];

/** The best of REFERENCE_TYPES in which `weights` values fit in `room` bytes. */
function referenceChoice(weights, room) {
  const fit = REFERENCE_TYPES.find((t) => weights * t.bytes <= room);
  if (!fit) throw new Error(`no float reference fits: ${weights * REFERENCE_TYPES.at(-1).bytes} bytes needed, ${room} free`);
  return fit;
}

/** The name of that type. */
export const referenceType = (weights, room) => referenceChoice(weights, room).type;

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

/** Throw unless a `/completion` response is one token after all of the `sent` prompt ids. */
export function checkCompletion(response, sent, step) {
  const { tokens_evaluated: read, tokens_predicted: made, truncated } = response;
  if (truncated !== false || read !== sent || made !== 1) throw new Error(`/completion at step ${step} read ${read} of ${sent} tokens and made ${made} (truncated: ${truncated})`);
}

/** Throw unless the server that answered with `props` (`/props`) was started as `alias`. */
export function checkOwn(props, alias) {
  if (props.model_alias !== alias) throw new Error(`port ${PORT} is another server's (model ${props.model_alias ?? 'unknown'})`);
}

async function waitHealthy(exited, alias, timeoutMs = 300_000) {
  const t0 = Date.now();
  const get = (path) => fetch(`http://127.0.0.1:${PORT}${path}`);
  let last = 'no response';
  while (Date.now() - t0 < timeoutMs) {
    if (exited.why) throw new Error(`llama-server ${exited.why} before it was healthy`);
    try {
      const r = await get('/health');
      if (r.ok) break;
      last = `HTTP ${r.status}`;
    } catch (e) {
      last = e.message; // not listening yet (model loading); kept for the timeout error
    }
    await new Promise((res) => setTimeout(res, 500));
  }
  if (Date.now() - t0 >= timeoutMs) throw new Error(`llama-server not healthy after ${timeoutMs} ms (last: ${last})`);
  checkOwn(await (await get('/props')).json(), alias);
}

const post = (path, body) => postJson(PORT, path, body);

/** The flags of a llama-server on `gguf`: `llamaArgs` are the model's own (models.mjs), `extra` the configuration's. */
export const serverArgs = ({ threads, context, llamaArgs = [] }, gguf, alias, extra) =>
  ['-m', gguf, '--port', String(PORT), '-t', String(threads), '-c', String(context), '-np', '1', '--no-warmup', '--alias', alias, ...llamaArgs, ...extra];

/** Run `fn` against a llama-server on `gguf` with `extra` flags; the server is gone afterwards. */
export async function withServer(o, gguf, extra, fn) {
  const alias = `parity-${randomUUID()}`;
  const proc = spawn(o.server, serverArgs(o, gguf, alias, extra), { stdio: ['ignore', 'inherit', 'inherit'] });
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
    await waitHealthy(exited, alias);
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
    const response = await send('/completion', stepRequest([...ids], sampled));
    checkCompletion(response, ids.length, i);
    const top = topOf(response, i);
    const id = forced ? forced[i] : top[0].id;
    steps.push({ id, top });
    ids.push(id);
  }
  return steps;
}

/** Throw when a step has fewer than CANDIDATES measured log-probs to judge by. */
export function checkCandidates(steps) {
  const at = candidatesOf(steps).findIndex((s) => s.length < CANDIDATES);
  if (at !== -1) throw new Error(`llama.cpp has only ${candidatesOf(steps)[at].length} measured log-probs at step ${at}, ${CANDIDATES} needed`);
}

/** llama.cpp's ids of `text`, special tokens in it included, as `{ id, piece }`. */
const tokenize = async (text, send = post) => (await send('/tokenize', { content: text, add_special: true, parse_special: true, with_pieces: true })).tokens;

/**
 * A chat as the GGUF's template renders it with enable_thinking set, llama-server's default, and
 * not. bfi leaves it undefined, and which of the two a template then takes is its own choice.
 */
export async function renderBoth(messages, send = post) {
  const render = async (thinking) => (await send('/apply-template', { messages, chat_template_kwargs: { enable_thinking: thinking } })).prompt;
  return { 'thinking on': await render(true), 'thinking off': await render(false) };
}

/** `prompt` (PROMPTS) as text and as this model's ids. */
export async function readPrompt({ name, text, messages, minTokens = 1 }, send = post) {
  const renderings = messages && (await renderBoth(messages, send));
  const used = renderings ? renderings['thinking on'] : text;
  const ids = (await tokenize(used, send)).map((t) => t.id);
  if (ids.length < minTokens) throw new Error(`prompt ${name} has ${ids.length} tokens in this model, ${minTokens} needed`);
  return { name, messages, renderings, text: used, prompt: ids };
}

/** Per prompt, its text, llama.cpp's ids of it and its raw-argmax greedy continuation with each step's top tokens. */
export const llamaRuns = (o, gguf, prompts) =>
  withServer(o, gguf, [], async () => {
    const sampled = plainToken(await tokenize('The answer is'));
    const runs = [];
    for (const p of prompts) {
      const input = { ...(await readPrompt(p)), sampled };
      const steps = await decodeSteps(input, o.n);
      checkCandidates(steps);
      runs.push({ ...input, generated: steps.map((s) => s.id), steps });
    }
    return runs;
  });

/** The steps of every plain run's prompt on one server, teacher-forced on that run's ids. */
const forcedSteps = (o, gguf, args, llamas) =>
  withServer(o, gguf, args, async () => {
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

/** What greedy_ids reads of a GGUF with `flags`. */
async function readTensors(o, gguf, run, ...flags) {
  const r = await run(o.bfi, [gguf, ...flags]);
  if (r.code !== 0) throw new Error(`greedy_ids ${flags[0]} exited ${r.code}: ${r.err.trim().slice(-400)}`);
  return JSON.parse(r.out.trim().split('\n').pop());
}

/** `{ tensor name: type name }`, the names of those whose weights are not floats. */
const quantizedOf = (types) => Object.keys(types).filter((name) => !FLOAT_TYPES.includes(types[name]));

/** The first, middle and last of `names`, each once. */
const some = (names) => [...new Set([names[0], names[names.length >> 1], names.at(-1)])];

/**
 * Throw unless the tensors of `source` (`{ name: values }`, elements spread over each) have the
 * same values in `converted`, up to `precision` x the tensor's largest.
 */
export function checkValues(source, converted, precision) {
  for (const [name, values] of Object.entries(source)) {
    const largest = Math.max(...values.map(Math.abs));
    if (!(largest > 0)) throw new Error(`${name} is all zeros in the model`);
    const at = values.findIndex((v, i) => !(Math.abs(v - converted[name]?.[i]) <= precision * largest));
    if (at !== -1) throw new Error(`${name} is ${values[at]} in the model and ${converted[name]?.[at]} in the reference (sampled element ${at})`);
  }
}

/** Throw unless every quantized tensor of `source` is stored as `type` in `converted`. */
export function checkConverted(source, converted, type) {
  const quantized = quantizedOf(source);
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
  const { type, precision } = referenceChoice(await readTensors(o, gguf, run, '--weights'), Math.min(freemem(), bavail * bsize));
  const file = join(dir, 'reference.gguf');
  try {
    const r = await run(join(dirname(o.server), 'llama-quantize'), ['--allow-requantize', gguf, file, type, String(o.threads)]);
    if (r.code !== 0) throw new Error(`llama-quantize to ${type} exited ${r.code}: ${r.err.trim().slice(-400)}`);
    const types = await readTensors(o, gguf, run, '--tensor-types');
    checkConverted(types, await readTensors(o, file, run, '--tensor-types'), type);
    const sampled = ['--tensor-values', some(quantizedOf(types)).join(',')];
    checkValues(await readTensors(o, gguf, run, ...sampled), await readTensors(o, file, run, ...sampled), precision);
    return { type, steps: await decode(o, file, llamas) };
  } finally {
    rmSync(file, { force: true });
  }
}
