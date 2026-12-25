// How well search by meaning finds code, for Bonsai 4B in several recipes, a model made for
// embeddings, and the index's keyword search (.github/workflows/embed-quality.yml):
//
//   prepare --code rust=DIR --code ts=DIR --tool EXE   the questions and chunks, in --out
//   embed --server EXE --gguf FILE --model NAME --shard I/N
//   report --tool EXE                                  from the vectors in --out
//
// The questions, recipes and metrics were fixed before the first run. EXE is bf-context's
// embed_quality example: it chunks and searches with the product's own code.
import { spawn } from 'node:child_process';
import { appendFileSync, cpSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { parseArgs } from 'node:util';

import { pickFiles, pickQueries, split } from './embed-quality-set.mjs';
import { report } from './embed-quality-report.mjs';
import { spawnCapture } from './engines-bench.mjs';
import { postJson } from './local-server.mjs';

const PER_CODE = { chunks: 550, queries: 150 };
const LEAST = { chunks: 1000, queries: 200 };
const PORT = 18091;
const CONTEXT = 4096;
const TOOL_LIMIT_MS = 60 * 60_000;

/** The instruction, in the form that Qwen3-Embedding documents. */
const instructed = (query) => `Instruct: Given a description of what a function does, retrieve the code that implements it\nQuery:${query}`;

/** `end`: the token after each text. Bonsai: the end token of its header, as the product takes. Qwen3-Embedding: <|endoftext|>. */
const MODELS = {
  'bonsai-4b': { end: 151645, poolings: ['last', 'mean'] },
  'qwen3-embedding-0.6b': { end: 151643, poolings: ['last'] },
};

const readJson = (file) => JSON.parse(readFileSync(file, 'utf8'));

/** Run embed_quality; what it found is left in `file`. */
async function tool(exe, args, file) {
  const r = await spawnCapture(exe, [...args, file], process.env, TOOL_LIMIT_MS);
  if (r.code !== 0) throw new Error(`${exe} ${args[0]} exited ${r.code}: ${r.err.slice(-600)}`);
  return readJson(file);
}

async function prepare(o) {
  const all = join(o.out, 'all');
  const found = [];
  for (const [lang, dir] of o.code.map((c) => c.split('='))) {
    const ending = lang === 'rust' ? '.rs' : '.ts';
    for (const file of readdirSync(dir, { recursive: true }).filter((f) => f.endsWith(ending) && !f.endsWith('.d.ts'))) {
      const path = `${lang}/${file.replaceAll('\\', '/')}`;
      const code = split(readFileSync(join(dir, file), 'utf8'), lang === 'rust');
      mkdirSync(dirname(join(all, path)), { recursive: true });
      writeFileSync(join(all, path), code.text);
      found.push(...code.found.map((f) => ({ ...f, path })));
    }
  }
  const langs = o.code.map((c) => c.split('=')[0]);
  const every = await tool(o.tool, ['chunks', all, join(o.out, 'all.db')], join(o.out, 'all.json'));
  const of = (lang, items) => items.filter((item) => item.path.startsWith(`${lang}/`));
  const files = langs.flatMap((lang) => pickFiles(of(lang, found), of(lang, every), PER_CODE));
  for (const file of files) cpSync(join(all, file), join(o.out, 'src', file), { recursive: true });
  rmSync(all, { recursive: true });
  const chunks = await tool(o.tool, ['chunks', join(o.out, 'src'), join(o.out, 'src.db')], join(o.out, 'chunks.json'));
  const queries = langs.flatMap((lang) => pickQueries(of(lang, found), chunks, PER_CODE.queries));
  console.log(`${files.length} files, ${chunks.length} chunks, ${queries.length} questions of ${found.length} documented functions in ${every.length} chunks`);
  if (chunks.length < LEAST.chunks || queries.length < LEAST.queries) throw new Error('too few chunks or questions');
  writeFileSync(join(o.out, 'set.json'), JSON.stringify({ queries, chunks }));
}

/** What to embed: the chunks, the questions, and the questions with the instruction. */
const texts = ({ queries, chunks }) => [...chunks.map((c) => c.text), ...queries.map((q) => q.query), ...queries.map((q) => instructed(q.query))];

const unit = (v) => {
  const length = Math.hypot(...v);
  return v.map((x) => x / length);
};
const POOL = {
  last: (rows) => unit(rows.at(-1)),
  mean: (rows) => unit(rows[0].map((_, i) => rows.reduce((sum, row) => sum + row[i], 0) / rows.length)),
};

async function embed(o) {
  const { end, poolings } = MODELS[o.model];
  const [shard, shards] = o.shard.split('/').map(Number);
  const args = ['-m', o.gguf, '--port', String(PORT), '-t', o.threads, '-c', String(CONTEXT), '-b', String(CONTEXT), '-ub', String(CONTEXT), '-np', '1', '--no-warmup', '--embedding', '--pooling', 'none'];
  const server = spawn(o.server, args, { stdio: ['ignore', 'ignore', 'inherit'] });
  try {
    for (let i = 0; !(await fetch(`http://127.0.0.1:${PORT}/health`).then((r) => r.ok, () => false)); i++) {
      if (i > 300 || server.exitCode !== null) throw new Error('llama-server did not start');
      await new Promise((r) => setTimeout(r, 1000));
    }
    const file = join(o.out, `vectors-${o.model}-${shard}.jsonl`);
    for (const [i, content] of texts(readJson(join(o.out, 'set.json'))).entries()) {
      if (i % shards !== shard) continue;
      const { tokens } = await postJson(PORT, '/tokenize', { content, add_special: false, parse_special: false });
      // The states of all tokens: both poolings from one pass.
      const [{ embedding }] = await postJson(PORT, '/embedding', { content: [...tokens, end], embd_normalize: -1 });
      if (embedding.length !== tokens.length + 1) throw new Error(`${embedding.length} states for ${tokens.length + 1} tokens`);
      const vectors = Object.fromEntries(poolings.map((p) => [p, Buffer.from(Float32Array.from(POOL[p](embedding)).buffer).toString('base64')]));
      appendFileSync(file, `${JSON.stringify({ i, vectors })}\n`);
    }
  } finally {
    server.kill('SIGKILL');
  }
}

async function makeReport(o) {
  const set = readJson(join(o.out, 'set.json'));
  const { queries, chunks } = set;
  const count = chunks.length + 2 * queries.length;
  const recipes = [];
  for (const [model, { poolings }] of Object.entries(MODELS)) {
    const rows = [];
    for (const f of readdirSync(o.out).filter((f) => f.startsWith(`vectors-${model}-`))) {
      for (const line of readFileSync(join(o.out, f), 'utf8').trim().split('\n')) {
        const row = JSON.parse(line);
        rows[row.i] = row.vectors;
      }
    }
    for (let i = 0; i < count; i++) if (!rows[i]) throw new Error(`${model}: text ${i} has no vector`);
    for (const pooling of poolings) {
      for (const [first, how] of [[chunks.length, ''], [chunks.length + queries.length, ', instruction']]) {
        const name = `${model}, ${pooling}${how}`;
        // The chunks' vectors, then the questions', as 32-bit floats.
        const used = [...rows.slice(0, chunks.length), ...rows.slice(first, first + queries.length)];
        const file = `${name.replace(/\W+/g, '-')}.f32`;
        writeFileSync(join(o.out, file), Buffer.concat(used.map((r) => Buffer.from(r[pooling], 'base64'))));
        recipes.push({ name, file });
      }
    }
  }
  const args = ['search', join(o.out, 'src'), join(o.out, 'src.db'), join(o.out, 'set.json'), ...recipes.map((r) => `${r.name}=${join(o.out, r.file)}`)];
  const ranks = await tool(o.tool, args, join(o.out, 'ranks.json'));
  const text = report(set, ranks);
  writeFileSync(join(o.out, 'results.md'), `${text}\n`);
  console.log(text);
}

if (process.argv[1]?.endsWith('embed-quality.mjs')) {
  const text = { type: 'string' };
  const { values, positionals } = parseArgs({ allowPositionals: true, options: { code: { ...text, multiple: true }, tool: text, server: text, gguf: text, model: text, shard: { ...text, default: '0/1' }, threads: { ...text, default: '4' }, out: { ...text, default: 'quality' } } });
  mkdirSync(values.out, { recursive: true });
  await { prepare, embed, report: makeReport }[positionals[0]](values);
}
