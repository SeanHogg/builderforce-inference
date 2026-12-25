// bfi's embeddings against llama.cpp's on one GGUF (.github/workflows/embed-parity.yml).
//
// Both sides embed the SAME token ids (bfi's, end token included), pool the LAST token's hidden
// state after the output norm and scale it to unit length, so what is left is the model.
//
// Run: node bench/embed-parity.mjs --server <llama-server> --gguf <file> --threads 4 --out <dir>
//        --corpus <checkout of a pinned commit> --bfi before=<embed_ids> --bfi after=<embed_ids>
//        [--search]
// It compares a few texts of growing length, or with --search the results of queries.
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { request } from 'node:http';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

import { QUERIES, corpus, retrievalReport } from './embed-retrieval.mjs';
import { spawnCapture } from './engines-bench.mjs';
import { PROMPTS } from './parity-prompts.mjs';

const PORT = 18090;
const CONTEXT = 16384;
/** One build of bfi embeds the whole corpus in one run. */
const BFI_TIMEOUT_MS = 150 * 60 * 1000;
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

/** POST `body`; `fetch` gives up on an answer that takes over five minutes, as a long text does. */
const post = (path, body) =>
  new Promise((resolve, reject) => {
    const req = request({ port: PORT, host: '127.0.0.1', path, method: 'POST', headers: { 'content-type': 'application/json' } }, (res) => {
      let text = '';
      res.setEncoding('utf8').on('data', (d) => (text += d)).on('error', reject);
      res.on('end', () => (res.statusCode === 200 ? resolve(JSON.parse(text)) : reject(new Error(`${path} ${res.statusCode}: ${text}`))));
    });
    req.on('error', reject).end(JSON.stringify(body));
  });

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
      const [{ embedding }] = await post('/embedding', { content: ids, embd_normalize: 2 });
      if (embedding.length !== 1) throw new Error(`${embedding.length} vectors: the pooling is not "last"`);
      out.push(embedding[0]);
    }
    return out;
  } finally {
    server.kill('SIGKILL');
    await new Promise((r) => (server.exitCode !== null || server.signalCode ? r() : server.once('exit', r)));
  }
}

/** `{ ids, embedding, ms }` per text, from an embed_ids binary; kept in the output directory. */
async function bfiEmbeddings([name, exe], o, texts) {
  const file = join(o.out, 'texts.json');
  writeFileSync(file, JSON.stringify(texts));
  const r = await spawnCapture(exe, [o.gguf, file], process.env, BFI_TIMEOUT_MS);
  if (r.code !== 0) throw new Error(`${exe} exited ${r.code}: ${r.err.slice(-400)}`);
  writeFileSync(join(o.out, `${name}.jsonl`), r.out);
  return r.out.trim().split('\n').map((line) => JSON.parse(line));
}

/** Search over a pinned corpus with each build of bfi and with llama.cpp. */
async function search(o, builds) {
  const passages = corpus(o.corpus);
  const texts = [...QUERIES.map(([query]) => query), ...passages.map((p) => p.text)];
  const runs = {};
  let ids;
  for (const build of builds) {
    const rows = await bfiEmbeddings(build, o, texts);
    runs[build[0]] = rows.map((row) => row.embedding);
    ids ??= rows.map((row) => row.ids);
  }
  runs['llama.cpp'] = await llamaEmbeddings(o, o.gguf, ids);
  return retrievalReport(passages, runs);
}

/** Cosine similarities of a few texts. */
async function similarity(o, builds) {
  const texts = textsOf(o.corpus);
  const runs = {};
  let ids;
  const ms = {};
  for (const build of builds) {
    const [name] = build;
    const rows = await bfiEmbeddings(build, o, Object.values(texts));
    runs[`bfi ${name}`] = rows.map((row) => row.embedding);
    ms[name] = rows.map((row) => row.ms);
    ids ??= rows.map((row) => row.ids);
  }
  runs['llama.cpp'] = await llamaEmbeddings(o, o.gguf, ids);
  runs['llama.cpp, rope scaling off'] = await llamaEmbeddings(o, o.gguf, ids, ['--rope-scaling', 'none']);

  const pairs = [['bfi before', 'bfi after'], ['bfi before', 'llama.cpp'], ['bfi after', 'llama.cpp'], ['bfi before', 'llama.cpp, rope scaling off']];
  const names = Object.keys(texts);
  const lines = [`Cosine similarity; last token, after the output norm, unit length on both sides.`, '', `| | ${names.map((n, i) => `${n} (${ids[i].length})`).join(' | ')} |`, `|---|${names.map(() => '---').join('|')}|`];
  for (const [a, b] of pairs) lines.push(`| ${a} / ${b} | ${names.map((_, i) => cosine(runs[a][i], runs[b][i]).toFixed(5)).join(' | ')} |`);
  lines.push('', 'Length of the vectors: ' + Object.entries(runs).map(([n, v]) => `${n} ${Math.hypot(...v[0]).toFixed(5)}`).join(', '));
  lines.push('', 'bfi forward pass, ms (one run each): ' + Object.entries(ms).map(([n, v]) => `${n} ${v.join(' ')}`).join('; '));
  return lines.join('\n');
}

async function main() {
  const { values: o } = parseArgs({ options: { server: { type: 'string' }, gguf: { type: 'string' }, corpus: { type: 'string' }, threads: { type: 'string', default: '4' }, out: { type: 'string', default: 'embed-out' }, bfi: { type: 'string', multiple: true }, search: { type: 'boolean', default: false } } });
  mkdirSync(o.out, { recursive: true });
  const builds = o.bfi.map((b) => b.split('='));
  const report = await (o.search ? search : similarity)(o, builds);
  writeFileSync(join(o.out, 'results.md'), `${report}\n`);
  console.log(report);
}

if (process.argv[1]?.endsWith('embed-parity.mjs')) await main();
