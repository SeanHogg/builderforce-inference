// bfi and llama.cpp on the 1,172 chunks and 300 questions of the embedding quality test (run
// 51863890088), on one runner: what each finds, and how long each takes. Bench only, never lands.
//
// Limits, fixed before the first run: against llama.cpp's vectors, bfi's find the answer first,
// and among the first ten, for a number of questions at most 3 of 300 apart, and MRR@10 is at
// most 0.01 apart; by meaning alone and together with the keyword search.
import { writeFileSync, readFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

import { instructed } from './embed-parity-texts.mjs';
import { bfiVectors, cosine, llamaVectors, mean } from './embed-parity.mjs';
import { spawnCapture } from './engines-bench.mjs';

const QUESTIONS_APART = 3;
const MRR_APART = 0.01;

const text = { type: 'string' };
const { values: o } = parseArgs({ options: { server: text, bfi: text, gguf: text, quality: text, tool: text, out: text } });
mkdirSync(o.out, { recursive: true });
const { queries, chunks } = JSON.parse(readFileSync(join(o.quality, 'set.json'), 'utf8'));
const texts = [...chunks.map((c) => c.text), ...queries.map((q) => instructed(q.query)), ...queries.map((q) => q.query)];
const lines = [];
const say = (line) => { lines.push(line); console.log(line); };
const failures = [];

/** Every text's row per engine at the first thread count; the times at all. */
let rows;
for (const threads of [4, 2]) {
  const now = { 'llama.cpp': await llamaVectors({ ...o, threads }, o.gguf, texts), bfi: await bfiVectors({ ...o, threads }, o.gguf, texts) };
  rows ??= now;
  for (const [engine, all] of Object.entries(now)) {
    const ms = (list) => mean(list.map((r) => r.ms)).toFixed(0);
    const tokens = mean(all.slice(0, chunks.length).map((r) => r.ids.length)).toFixed(0);
    say(`- ${threads} threads, ${engine}: ${ms(all.slice(0, chunks.length))} ms per chunk (${tokens} tokens), ${ms(all.slice(chunks.length, chunks.length + queries.length))} ms per question with the instruction, ${ms(all.slice(chunks.length + queries.length))} ms without`);
  }
}

const cosines = texts.map((_, i) => cosine(rows.bfi[i].vector, rows['llama.cpp'][i].vector));
const differ = texts.filter((_, i) => rows.bfi[i].ids.join() !== rows['llama.cpp'][i].ids.join()).length;
const sorted = [...cosines].sort((a, b) => a - b);
say(`- cosine over ${texts.length} texts: least ${sorted[0].toFixed(6)}, 1st percentile ${sorted[Math.floor(texts.length / 100)].toFixed(6)}, mean ${mean(cosines).toFixed(6)}; ${differ} texts with other token ids`);

const f32 = (list) => Buffer.concat(list.map((r) => Buffer.from(Float32Array.from(r.vector).buffer)));
const args = ['search', join(o.quality, 'src'), join(o.quality, 'src.db'), join(o.quality, 'set.json')];
for (const [engine, all] of Object.entries(rows)) {
  for (const [how, first] of [['instruction', chunks.length], ['plain', chunks.length + queries.length]]) {
    const file = join(o.out, `${engine}-${how}.f32`);
    writeFileSync(file, f32([...all.slice(0, chunks.length), ...all.slice(first, first + queries.length)]));
    args.push(`${engine}, ${how}=${file}`);
  }
}
const ranksFile = join(o.out, 'ranks.json');
const r = await spawnCapture(o.tool, [...args, ranksFile], process.env, 60 * 60_000);
if (r.code !== 0) throw new Error(`search exited ${r.code}: ${r.err.slice(-600)}`);
const ranks = JSON.parse(readFileSync(ranksFile, 'utf8'));
const measures = (list) => ({ first: list.filter((x) => x === 1).length, ten: list.filter((x) => x > 0).length, mrr: mean(list.map((x) => (x > 0 ? 1 / x : 0))) });
say('\n| search by | first of 300 | first ten | MRR@10 |\n|---|---|---|---|');
for (const [name, list] of Object.entries(ranks)) {
  const m = measures(list);
  say(`| ${name} | ${m.first} | ${m.ten} | ${m.mrr.toFixed(3)} |`);
  if (!name.startsWith('bfi')) continue;
  const l = measures(ranks[name.replace('bfi', 'llama.cpp')]);
  if (Math.abs(m.first - l.first) > QUESTIONS_APART || Math.abs(m.ten - l.ten) > QUESTIONS_APART || Math.abs(m.mrr - l.mrr) > MRR_APART) failures.push(name);
}
say(`\n**${failures.length ? `FAIL: ${failures.join('; ')}` : 'PASS'}**`);
writeFileSync(join(o.out, 'results.md'), `${lines.join('\n')}\n`);
writeFileSync(join(o.out, 'cosines.json'), JSON.stringify(cosines));
if (failures.length) process.exitCode = 1;
