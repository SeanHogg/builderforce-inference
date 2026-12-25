// bfi's embeddings against llama.cpp's on one GGUF (.github/workflows/embed-parity.yml).
//
// Both sides embed the SAME token ids (bfi's, end token included), pool the LAST token's hidden
// state after the output norm and scale it to unit length, so what is left is the model.
//
// Run: node bench/embed-parity.mjs --server <llama-server> --gguf <file> --threads 4 --out <dir>
//        --corpus <checkout of a pinned commit> --bfi before=<embed_ids> --bfi after=<embed_ids>
//        [--float <the GGUF as F16>]
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

import { QUERIES, corpus, retrievalReport } from './embed-retrieval.mjs';
import { spawnCapture } from './engines-bench.mjs';
import { PROMPTS } from './parity-prompts.mjs';

const PORT = 18090;
const CONTEXT = 16384;
/** One build of bfi embeds the whole corpus in one run. */
const BFI_TIMEOUT_MS = 70 * 60 * 1000;
/** What an index embeds: queries, a chunk of code, prose, the app's longest input, and one past 8192 tokens; code from `root`. */
export function textsOf(root) {
  const source = (file, length) => readFileSync(join(root, 'crates', file), 'utf8').slice(0, length);
  return {
    query: 'where is the rotary position embedding computed',
    sentence: 'The lighthouse at Carrow Point was finished in the autumn of 1871.',
    code: source('bfi-core/src/cpu/rope.rs', 900),
    prose: PROMPTS.find((p) => p.name === 'long').text,
    file: source('bfi-models/src/family.rs', 3800),
    'past 8192': ['bfi-core/src/par.rs', 'bfi-models/src/qwen3.rs', 'bfi-models/src/dense.rs'].map((f) => source(f)).join('\n').slice(0, 36000),
  };
}

export function cosine(a, b) {
  if (a.length !== b.length) throw new Error(`${a.length} and ${b.length} dimensions`);
  const dot = (x, y) => x.reduce((sum, v, i) => sum + v * y[i], 0);
  return dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b));
}

/** The unit vector llama-server gives for each list of ids. */
async function llamaEmbeddings(o, gguf, inputs, extra = []) {
  const size = String(CONTEXT);
  const args = ['-m', gguf, '--port', String(PORT), '-t', o.threads, '-c', size, '-b', size, '-ub', size, '-np', '1', '--no-warmup', '--embedding', '--pooling', 'last', ...extra];
  const server = spawn(o.server, args, { stdio: ['ignore', 'inherit', 'inherit'] });
  try {
    for (let i = 0; ; i++) {
      if (await fetch(`http://127.0.0.1:${PORT}/health`).then((r) => r.ok, () => false)) break;
      if (i > 300 || server.exitCode !== null) throw new Error('llama-server did not start');
      await new Promise((r) => setTimeout(r, 1000));
    }
    const out = [];
    for (const ids of inputs) {
      const r = await fetch(`http://127.0.0.1:${PORT}/embedding`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ content: ids, embd_normalize: 2 }) });
      if (!r.ok) throw new Error(`/embedding ${r.status}: ${await r.text()}`);
      const [{ embedding }] = await r.json();
      if (embedding.length !== 1) throw new Error(`${embedding.length} vectors: the pooling is not "last"`);
      out.push(embedding[0]);
    }
    return out;
  } finally {
    server.kill('SIGKILL');
    await new Promise((r) => (server.exitCode !== null || server.signalCode ? r() : server.once('exit', r)));
  }
}

/** `{ ids, embedding, ms }` per text, from an embed_ids binary. */
async function bfiEmbeddings(exe, o, texts) {
  const file = join(o.out, 'texts.json');
  writeFileSync(file, JSON.stringify(texts));
  const r = await spawnCapture(exe, [o.gguf, file], process.env, BFI_TIMEOUT_MS);
  if (r.code !== 0) throw new Error(`${exe} exited ${r.code}: ${r.err.slice(-400)}`);
  return r.out.trim().split('\n').map((line) => JSON.parse(line));
}

/** Search over a pinned corpus with each build of bfi and with llama.cpp. */
async function retrieval(o, builds) {
  const passages = corpus(o.corpus);
  const texts = [...QUERIES.map(([query]) => query), ...passages.map((p) => p.text)];
  const runs = {};
  let ids;
  for (const [name, exe] of builds) {
    const rows = await bfiEmbeddings(exe, o, texts);
    runs[name] = rows.map((row) => row.embedding);
    ids ??= rows.map((row) => row.ids);
  }
  runs['llama.cpp'] = await llamaEmbeddings(o, o.gguf, ids);
  return retrievalReport(passages, runs);
}

async function main() {
  const { values: o } = parseArgs({ options: { server: { type: 'string' }, gguf: { type: 'string' }, float: { type: 'string' }, corpus: { type: 'string' }, threads: { type: 'string', default: '4' }, out: { type: 'string', default: 'embed-out' }, bfi: { type: 'string', multiple: true } } });
  mkdirSync(o.out, { recursive: true });
  const texts = textsOf(o.corpus);
  const builds = o.bfi.map((b) => b.split('='));
  const runs = {};
  let ids;
  const ms = {};
  for (const [name, exe] of builds) {
    const rows = await bfiEmbeddings(exe, o, Object.values(texts));
    runs[`bfi ${name}`] = rows.map((row) => row.embedding);
    ms[name] = rows.map((row) => row.ms);
    ids ??= rows.map((row) => row.ids);
  }
  runs['llama.cpp'] = await llamaEmbeddings(o, o.gguf, ids);
  runs['llama.cpp, rope scaling off'] = await llamaEmbeddings(o, o.gguf, ids, ['--rope-scaling', 'none']);
  if (o.float) runs['llama.cpp F16'] = await llamaEmbeddings(o, o.float, ids);

  const pairs = [['bfi before', 'bfi after'], ['bfi before', 'llama.cpp'], ['bfi after', 'llama.cpp'], ['bfi before', 'llama.cpp, rope scaling off']];
  if (o.float) pairs.push(['bfi before', 'llama.cpp F16'], ['bfi after', 'llama.cpp F16'], ['llama.cpp', 'llama.cpp F16']);
  const names = Object.keys(texts);
  const lines = [`Cosine similarity; last token, after the output norm, unit length on both sides.`, '', `| | ${names.map((n, i) => `${n} (${ids[i].length})`).join(' | ')} |`, `|---|${names.map(() => '---').join('|')}|`];
  for (const [a, b] of pairs) lines.push(`| ${a} / ${b} | ${names.map((_, i) => cosine(runs[a][i], runs[b][i]).toFixed(5)).join(' | ')} |`);
  lines.push('', 'Length of the vectors: ' + Object.entries(runs).map(([n, v]) => `${n} ${Math.hypot(...v[0]).toFixed(5)}`).join(', '));
  lines.push('', 'bfi forward pass, ms (one run each): ' + Object.entries(ms).map(([n, v]) => `${n} ${v.join(' ')}`).join('; '));
  const report = (all) => {
    writeFileSync(join(o.out, 'results.md'), `${all.join('\n')}\n`);
    return all;
  };
  console.log(report(lines).join('\n'));
  console.log(report([...lines, '', await retrieval(o, builds)]).at(-1));
}

if (process.argv[1]?.endsWith('embed-parity.mjs')) await main();
