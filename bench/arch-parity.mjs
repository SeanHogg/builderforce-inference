// Greedy-equivalence check of bfi against llama.cpp, one GGUF per architecture family
// (.github/workflows/arch-parity.yml, COM-G042).
//
// Per model: start llama.cpp's prebuilt `llama-server` on it, tokenize the fixed prompt there
// (`/tokenize`, BOS per the GGUF) and decode N tokens greedily, one `/completion` per token,
// reading the most likely tokens' log-probabilities (`n_probs`). The next id is the most
// likely token of those RAW logits, not the sampler's pick: the request sets ignore_eos so a
// step never stops, which bans every end-of-generation token in the sampler, and bfi's
// `greedy_ids` bans none. Then:
//   - `greedy_ids` runs on the SAME prompt ids, greedily, and again teacher-forced on
//     llama.cpp's ids, printing its log-probs of llama.cpp's candidates at every step;
//   - llama.cpp runs teacher-forced on its own ids under each CONTROLS configuration: how much
//     it differs from itself is the only source of the near-tie tolerance.
// The verdict rule (identical / near-tie / different) is in parity-verdict.mjs. bfi's own
// tokenization of the prompt is compared too and reported apart, so a tokenizer gap is not
// read as a model gap (or hidden by one).
//
// Run: node bench/arch-parity.mjs --server <llama-server> --bfi <greedy_ids> --threads 4
//        --model llama=/m/smollm2.gguf --model gemma3=/m/gemma.gguf [--n 32] [--out parity-out]
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { kv, spawnCapture } from './engines-bench.mjs';
import { CONTROLS, N_PROBS, TOLERANCE_FACTOR, candidatesOf, closeness, firstDivergence, fmt, judge } from './parity-verdict.mjs';

export { firstDivergence };

export const PROMPT = 'The capital of France is';
export const N_TOKENS = 32;
const PORT = 18080;

export function parseParityArgs(argv) {
  const o = { server: '', bfi: '', model: [], threads: 4, n: N_TOKENS, out: 'parity-out' };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (!k.startsWith('--')) throw new Error(`unexpected argument ${k}`);
    const v = argv[++i];
    if (v === undefined) throw new Error(`missing value for ${k}`);
    const key = k.slice(2);
    if (key === 'model') o.model.push(kv(v));
    else if (key === 'threads' || key === 'n') o[key] = Number(v);
    else if (key === 'server' || key === 'bfi' || key === 'out') o[key] = v;
    else throw new Error(`unknown option ${k}`);
  }
  if (!o.server || !o.bfi || o.model.length === 0) throw new Error('--server, --bfi and at least one --model are required');
  return o;
}

/**
 * One model's verdicts. With `llama.steps`, `bfi.forced` and `controls` the log-probs are
 * compared too; without them a differing id is `different` (nothing shows it is a near-tie).
 */
export function compareRun(name, llama, bfi, controls = []) {
  const gen = firstDivergence(llama.generated, bfi.generated);
  const tok = firstDivergence(llama.prompt, bfi.tokenized);
  // Up to and including the first divergence both bfi passes saw the same context.
  const upTo = gen === -1 ? bfi.generated.length : gen + 1;
  const unstable = (bfi.forced ?? []).slice(0, upTo).findIndex((f, i) => f.argmax !== bfi.generated[i]);
  if (unstable !== -1) throw new Error(`bfi's two passes disagree at token ${unstable}: ${bfi.generated[unstable]} vs ${bfi.forced[unstable].argmax}`);
  const numbers = llama.steps && bfi.forced ? closeness(llama, bfi, controls) : null;
  return {
    name,
    ...judge(gen, numbers),
    generatedEqual: gen === -1,
    tokenizerEqual: tok === -1,
    divergesAt: gen,
    tokenizerDivergesAt: tok,
    closeness: numbers,
    llama,
    bfi,
  };
}

/** A run fails on an error, a `different` verdict, or a tokenization difference. */
export const failed = (r) => Boolean(r.error) || r.verdict === 'different' || !r.tokenizerEqual;

const VERDICT_LABEL = { identical: 'identical', 'near-tie': 'NEAR-TIE (ids differ)', different: 'DIFFERENT' };

export function toMarkdown(results, meta) {
  const yes = (b) => (b ? 'identical' : 'DIFFERENT');
  const lines = [
    '## bfi vs llama.cpp greedy equivalence',
    '',
    `prompt ${JSON.stringify(meta.prompt)}, ${meta.n} greedy tokens, llama.cpp ${meta.llamaTag ?? '?'}`,
    '',
    `Δ = |log-prob difference| against llama.cpp over its own ids. Tolerance = ${TOLERANCE_FACTOR} × the largest Δ of llama.cpp against itself. A near-tie needs both margins and bfi's max Δ within it.`,
    '',
    '| model | generated ids | first diverging token | prompt tokenization | bfi max Δ | bfi mean Δ | llama.cpp self max Δ | tolerance | llama.cpp margin | bfi margin |',
    '|---|---|---|---|---|---|---|---|---|---|',
  ];
  const notes = [];
  for (const r of results) {
    if (r.error) {
      lines.push(`| ${r.name} | ERROR: ${r.error.replace(/\|/g, '/')} | | | | | | | | |`);
      continue;
    }
    const c = r.closeness;
    const cells = [c?.bfi.max, c?.bfi.mean, c?.selfMax, c?.tolerance, c?.competing?.llamaMargin, c?.competing?.bfiMargin].map(fmt);
    lines.push(`| ${r.name} | ${VERDICT_LABEL[r.verdict]} | ${r.divergesAt === -1 ? '-' : r.divergesAt} | ${yes(r.tokenizerEqual)} | ${cells.join(' | ')} |`);
    notes.push(...describe(r));
  }
  return [...lines, '', ...notes].join('\n') + '\n';
}

/** The details behind one row: the control runs, the competing tokens, why it failed. */
export function describe(r) {
  const c = r.closeness;
  if (!c) return [];
  const out = c.controls.map(
    (k) => `- ${r.name}: llama.cpp ${k.name} vs itself: max Δ ${fmt(k.max)}, mean Δ ${fmt(k.mean)} (${k.compared} compared, ${k.missing} missing)`,
  );
  out.push(`- ${r.name}: bfi max Δ ${fmt(c.bfi.max)} at step ${c.bfi.maxStep}, token ${c.bfi.maxId} (${c.bfi.compared} compared, ${c.bfi.missing} missing)`);
  if (c.competing) {
    const { llama, bfi, llamaMargin, bfiMargin } = c.competing;
    out.push(`- ${r.name}: at token ${r.divergesAt} llama.cpp picks ${llama} by ${fmt(llamaMargin)}, bfi picks ${bfi} by ${fmt(bfiMargin)}`);
  }
  for (const why of r.reasons) out.push(`- ${r.name}: not a near-tie: ${why}`);
  return out;
}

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
async function decodeSteps(prompt, n, forced) {
  const steps = [];
  const ids = [...prompt];
  for (let i = 0; i < n; i++) {
    const top = topOf(
      await post('/completion', {
        prompt: ids,
        n_predict: 1,
        n_probs: N_PROBS,
        temperature: 0,
        top_k: 1,
        samplers: ['top_k'],
        ignore_eos: true,
        cache_prompt: true, // the ids so far stay in the KV cache: each step decodes one token
      }),
      i,
    );
    const id = forced ? forced[i] : top[0].id;
    steps.push({ id, top });
    ids.push(id);
  }
  return steps;
}

/** llama.cpp's prompt ids and its raw-argmax greedy continuation, with each step's top tokens. */
const llamaRun = (o, gguf) =>
  withServer(o.server, gguf, o.threads, [], async () => {
    const { tokens: prompt } = await post('/tokenize', { content: PROMPT, add_special: true });
    const steps = await decodeSteps(prompt, o.n);
    return { prompt, generated: steps.map((s) => s.id), steps };
  });

/** Every control configuration, teacher-forced on the base run's ids. */
async function controlRuns(o, gguf, llama) {
  const runs = [];
  for (const { name, args } of CONTROLS) {
    const steps = await withServer(o.server, gguf, o.threads, args, () => decodeSteps(llama.prompt, o.n, llama.generated));
    runs.push({ name, steps });
  }
  return runs;
}

async function bfiRun(o, gguf, llama) {
  const candidates = candidatesOf(llama.steps).map((step) => step.map((t) => t.id).join(','));
  const args = [gguf, '--prompt', PROMPT, '--ids', llama.prompt.join(','), '-n', String(o.n)];
  args.push('--force', llama.generated.join(','), '--candidates', candidates.join(';'));
  const r = await spawnCapture(o.bfi, args);
  if (r.code !== 0) throw new Error(`greedy_ids exited ${r.code}: ${r.err.trim().slice(-400)}`);
  return JSON.parse(r.out.trim().split('\n').pop());
}

async function main() {
  const o = parseParityArgs(process.argv.slice(2));
  mkdirSync(o.out, { recursive: true });
  const results = [];
  for (const [name, gguf] of o.model) {
    try {
      const llama = await llamaRun(o, gguf);
      const bfi = await bfiRun(o, gguf, llama);
      const controls = await controlRuns(o, gguf, llama);
      const r = compareRun(name, llama, bfi, controls);
      results.push(r);
      console.log(`${name}: generated ${r.verdict}${r.generatedEqual ? '' : ` (differ at ${r.divergesAt})`}; tokenizer ${r.tokenizerEqual ? 'identical' : `differs at ${r.tokenizerDivergesAt}`}`);
      console.log(describe(r).join('\n'));
      if (!r.generatedEqual) console.log(`  llama.cpp ${JSON.stringify(llama.generated)}\n  bfi       ${JSON.stringify(bfi.generated)}`);
      if (!r.tokenizerEqual) console.log(`  llama.cpp prompt ${JSON.stringify(llama.prompt)}\n  bfi prompt       ${JSON.stringify(bfi.tokenized)}`);
    } catch (e) {
      console.error(`${name}: ${e.message}`);
      results.push({ name, error: e.message });
    }
  }
  const meta = { prompt: PROMPT, n: o.n, llamaTag: process.env.LLAMA_TAG, toleranceFactor: TOLERANCE_FACTOR, controls: CONTROLS };
  writeFileSync(join(o.out, 'results.json'), JSON.stringify({ meta, results }, null, 2));
  writeFileSync(join(o.out, 'results.md'), toMarkdown(results, meta));
  const bad = results.filter(failed);
  if (bad.length) {
    console.error(`parity failed: ${bad.map((r) => r.name).join(', ')}`);
    process.exit(1);
  }
}

if (process.argv[1]?.endsWith('arch-parity.mjs')) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
