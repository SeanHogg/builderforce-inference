// Greedy-equivalence check of bfi against llama.cpp, one GGUF per architecture family
// (.github/workflows/arch-parity.yml, COM-G042).
//
// Per model: start llama.cpp's prebuilt `llama-server` on it, tokenize the fixed prompt
// there (`/tokenize`, BOS per the GGUF), and generate N tokens greedily (`/completion`
// with temperature 0, top-k 1, ignore_eos, the token ids returned). Then run bfi's
// `greedy_ids` example on the SAME prompt ids. Pass = identical generated ids. bfi's own
// tokenization of the prompt is compared too and reported as a separate verdict, so a
// tokenizer gap is not read as a model gap (or hidden by one).
//
// Run: node bench/arch-parity.mjs --server <llama-server> --bfi <greedy_ids> --threads 4
//        --model llama=/m/smollm2.gguf --model gemma3=/m/gemma.gguf [--n 32] [--out parity-out]
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { kv, spawnCapture } from './engines-bench.mjs';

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

/** The first index where two id lists differ, or -1 when they are equal. */
export function firstDivergence(a, b) {
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i;
  return -1;
}

/** One model's verdicts from llama.cpp's and bfi's ids. */
export function compareRun(name, llama, bfi) {
  const gen = firstDivergence(llama.generated, bfi.generated);
  const tok = firstDivergence(llama.prompt, bfi.tokenized);
  return {
    name,
    generatedEqual: gen === -1,
    tokenizerEqual: tok === -1,
    divergesAt: gen,
    tokenizerDivergesAt: tok,
    llama,
    bfi,
  };
}

export function toMarkdown(results, meta) {
  const yes = (b) => (b ? 'identical' : 'DIFFERENT');
  const lines = [
    '## bfi vs llama.cpp greedy equivalence',
    '',
    `prompt ${JSON.stringify(meta.prompt)}, ${meta.n} greedy tokens, llama.cpp ${meta.llamaTag ?? '?'}`,
    '',
    '| model | generated ids | first diverging token | prompt tokenization |',
    '|---|---|---|---|',
  ];
  for (const r of results) {
    if (r.error) lines.push(`| ${r.name} | ERROR: ${r.error.replace(/\|/g, '/')} | | |`);
    else lines.push(`| ${r.name} | ${yes(r.generatedEqual)} | ${r.divergesAt === -1 ? '-' : r.divergesAt} | ${yes(r.tokenizerEqual)} |`);
  }
  return lines.join('\n') + '\n';
}

async function waitHealthy(timeoutMs = 300_000) {
  const t0 = Date.now();
  let last = 'no response';
  while (Date.now() - t0 < timeoutMs) {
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

/** llama.cpp's prompt ids and greedy continuation of them. */
async function llamaIds(server, gguf, threads, n) {
  const proc = spawn(server, ['-m', gguf, '--port', String(PORT), '-t', String(threads), '-c', '512', '-np', '1', '--no-warmup'], {
    stdio: ['ignore', 'inherit', 'inherit'],
  });
  try {
    await waitHealthy();
    const { tokens: prompt } = await post('/tokenize', { content: PROMPT, add_special: true });
    const done = await post('/completion', {
      prompt,
      n_predict: n,
      temperature: 0,
      top_k: 1,
      samplers: ['top_k'],
      ignore_eos: true,
      cache_prompt: false,
      return_tokens: true,
    });
    if (!Array.isArray(done.tokens)) throw new Error('/completion returned no token ids (return_tokens)');
    return { prompt, generated: done.tokens, text: done.content };
  } finally {
    proc.kill('SIGKILL');
  }
}

async function bfiIds(exe, gguf, promptIds, n) {
  const r = await spawnCapture(exe, [gguf, '--prompt', PROMPT, '--ids', promptIds.join(','), '-n', String(n)]);
  if (r.code !== 0) throw new Error(`greedy_ids exited ${r.code}: ${r.err.trim().slice(-400)}`);
  return JSON.parse(r.out.trim().split('\n').pop());
}

async function main() {
  const o = parseParityArgs(process.argv.slice(2));
  mkdirSync(o.out, { recursive: true });
  const results = [];
  for (const [name, gguf] of o.model) {
    try {
      const llama = await llamaIds(o.server, gguf, o.threads, o.n);
      const bfi = await bfiIds(o.bfi, gguf, llama.prompt, o.n);
      const r = compareRun(name, llama, bfi);
      results.push(r);
      console.log(`${name}: generated ${r.generatedEqual ? 'identical' : `differ at ${r.divergesAt}`}; tokenizer ${r.tokenizerEqual ? 'identical' : `differs at ${r.tokenizerDivergesAt}`}`);
      if (!r.generatedEqual) console.log(`  llama.cpp ${JSON.stringify(llama.generated)}\n  bfi       ${JSON.stringify(bfi.generated)}`);
      if (!r.tokenizerEqual) console.log(`  llama.cpp prompt ${JSON.stringify(llama.prompt)}\n  bfi prompt       ${JSON.stringify(bfi.tokenized)}`);
    } catch (e) {
      console.error(`${name}: ${e.message}`);
      results.push({ name, error: e.message });
    }
  }
  const meta = { prompt: PROMPT, n: o.n, llamaTag: process.env.LLAMA_TAG };
  writeFileSync(join(o.out, 'results.json'), JSON.stringify({ meta, results }, null, 2));
  writeFileSync(join(o.out, 'results.md'), toMarkdown(results, meta));
  const failed = results.filter((r) => r.error || !r.generatedEqual || !r.tokenizerEqual);
  if (failed.length) {
    console.error(`parity failed: ${failed.map((r) => r.name).join(', ')}`);
    process.exit(1);
  }
}

if (process.argv[1]?.endsWith('arch-parity.mjs')) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
