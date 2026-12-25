// The llama.cpp side of bench/arch-parity.mjs (COM-G042): start `llama-server` on a model,
// read its raw log-probabilities one step at a time, and do so again under each control
// configuration of bench/parity-verdict.mjs.
import { spawn } from 'node:child_process';
import { cpSync, readdirSync, realpathSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

import { CONTROLS, N_PROBS } from './parity-verdict.mjs';

const PORT = 18080;

// A CPU backend build of a llama.cpp release: libggml-cpu-haswell.so, ggml-cpu-x64.dll, ...
const CPU_LIB = /^(?:lib)?ggml-cpu-(.+)\.(?:so|dll)$/;

/**
 * Copy the release `server` belongs to into `dest` with `variant` as its only CPU backend, and
 * return the copied server. llama.cpp loads the best-scoring CPU library found beside its
 * executable (/proc/self/exe, so a symlink to the server would not do) and has no switch to
 * pick another; GGML_BACKEND_PATH only adds one.
 */
export function singleVariantServer(server, variant, dest) {
  const exe = realpathSync(server);
  const release = dirname(exe);
  const variants = readdirSync(release).map((f) => CPU_LIB.exec(f)?.[1]).filter(Boolean);
  if (!variants.includes(variant)) throw new Error(`no ggml-cpu-${variant} library beside ${exe} (found: ${variants.join(', ') || 'none'})`);
  const wanted = (path) => (CPU_LIB.exec(basename(path))?.[1] ?? variant) === variant;
  // verbatim: libfoo.so.1 -> libfoo.so.1.2 must stay a link inside the copy
  cpSync(release, dest, { recursive: true, verbatimSymlinks: true, filter: wanted });
  return join(dest, basename(exe));
}

/** CONTROLS with the server each one runs, or the `error` that keeps it from running. */
export function controlServers(server, root) {
  return CONTROLS.map((c) => {
    if (!c.cpuVariant) return { ...c, server };
    try {
      return { ...c, server: singleVariantServer(server, c.cpuVariant, join(root, c.name)) };
    } catch (e) {
      return { ...c, error: e.message }; // reported per model: the control is listed as not run
    }
  });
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
  const args = ['-m', gguf, '--port', String(PORT), '-t', String(threads), '-c', '512', '-np', '1', '--no-warmup', ...extra];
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

/** Decode `n` steps after `prompt`, feeding `forced` ids, or the most likely ones without it. */
async function decodeSteps({ prompt, sampled }, n, forced) {
  const steps = [];
  const ids = [...prompt];
  for (let i = 0; i < n; i++) {
    const top = topOf(await post('/completion', stepRequest(ids, sampled)), i);
    const id = forced ? forced[i] : top[0].id;
    steps.push({ id, top });
    ids.push(id);
  }
  return steps;
}

/** llama.cpp's ids of `text` and its raw-argmax greedy continuation, with each step's top tokens. */
export const llamaRun = (o, gguf, text) =>
  withServer(o.server, gguf, o.threads, [], async () => {
    const { tokens } = await post('/tokenize', { content: text, add_special: true, with_pieces: true });
    const input = { prompt: tokens.map((t) => t.id), sampled: plainToken(tokens) };
    const steps = await decodeSteps(input, o.n);
    return { ...input, generated: steps.map((s) => s.id), steps };
  });

/** Every control of `controls` (controlServers), teacher-forced on the base run's ids. */
export async function controlRuns(o, gguf, llama, controls) {
  const runs = [];
  for (const { name, matmul, args, server, error } of controls) {
    const steps = error ? null : await withServer(server, gguf, o.threads, args, () => decodeSteps(llama, o.n, llama.generated));
    runs.push({ name, matmul, error, steps });
  }
  return runs;
}
