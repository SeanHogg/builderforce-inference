// bfi and llama.cpp on the chunks and questions of the embedding quality test (run 51863890088).
// Bench only. The data requirements and limits fixed before the first run are in embed-verdict.mjs.
import { appendFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

import { bothEngines } from './embed-both.mjs';
import { WIDTH } from './embed-grouped.mjs';
import { instructed } from './embed-parity-texts.mjs';
import { cosine, mean } from './embed-parity.mjs';
import { CHUNKS, QUERIES, judge, setFailures } from './embed-verdict.mjs';
import { spawnCapture } from './engines-bench.mjs';

const read = (file) => JSON.parse(readFileSync(file, 'utf8'));
const f32 = (list) => Buffer.concat(list.map((r) => Buffer.from(Float32Array.from(r.vector).buffer)));

function timing(engine, threads, all, count) {
  if (all.length !== count) throw new Error(`${engine} gave ${all.length} rows for ${count} texts`);
  for (const [i, row] of all.entries()) {
    if (row.vector?.length !== WIDTH || !row.vector.every(Number.isFinite)) throw new Error(`${engine} row ${i} needs ${WIDTH} finite values`);
    if (!(Number.isFinite(row.ms) && row.ms >= 0)) throw new Error(`${engine} row ${i} has no valid timing`);
  }
  const ms = (list) => mean(list.map((r) => r.ms)).toFixed(0);
  const tokens = mean(all.slice(0, CHUNKS).map((r) => r.ids.length)).toFixed(0);
  return `- ${threads} threads, ${engine}: ${ms(all.slice(0, CHUNKS))} ms per chunk (${tokens} tokens), ${ms(all.slice(CHUNKS, CHUNKS + QUERIES))} ms per question with the instruction, ${ms(all.slice(CHUNKS + QUERIES))} ms without`;
}

function compare(rows, out, say) {
  const llama = rows['llama.cpp'];
  const cosines = rows.bfi.map((row, i) => cosine(row.vector, llama[i].vector));
  if (!cosines.every(Number.isFinite)) throw new Error('Non-finite cosine');
  writeFileSync(join(out, 'cosines.json'), JSON.stringify(cosines));
  const differ = rows.bfi.filter((row, i) => row.ids.join() !== llama[i].ids.join()).length;
  const sorted = cosines.sort((a, b) => a - b);
  say(`- cosine over ${sorted.length} texts: least ${sorted[0].toFixed(6)}, 1st percentile ${sorted[Math.floor(sorted.length / 100)].toFixed(6)}, mean ${mean(sorted).toFixed(6)}, ${differ} texts with other token ids`);
}

async function search(o, rows, spawn) {
  const args = ['search', join(o.quality, 'src'), join(o.quality, 'src.db'), join(o.quality, 'set.json')];
  for (const [engine, all] of Object.entries(rows)) {
    for (const [how, first] of [['instruction', CHUNKS], ['plain', CHUNKS + QUERIES]]) {
      const file = join(o.out, `${engine}-${how}.f32`);
      writeFileSync(file, f32([...all.slice(0, CHUNKS), ...all.slice(first, first + QUERIES)]));
      args.push(`${engine}, ${how}=${file}`);
    }
  }
  const ranksFile = join(o.out, 'ranks.json');
  rmSync(ranksFile, { force: true });
  const r = await spawn(o.tool, [...args, ranksFile], process.env, 60 * 60_000);
  if (r.code !== 0) throw new Error(`search exited ${r.code}: ${r.err.slice(-600)}`);
  return judge(read(ranksFile));
}

/** Keep each completed measurement in the artifact even if a later step fails. */
export async function run(o, { embed = bothEngines, spawn = spawnCapture } = {}) {
  mkdirSync(o.out, { recursive: true });
  const report = join(o.out, 'results.md');
  writeFileSync(report, '');
  const say = (line) => { appendFileSync(report, line + '\n'); console.log(line); };
  try {
    const set = read(join(o.quality, 'set.json'));
    const errors = setFailures(set);
    if (errors.length) throw new Error(errors.join(', '));
    const { queries, chunks } = set;
    const texts = [...chunks.map((c) => c.text), ...queries.map((q) => instructed(q.query)), ...queries.map((q) => q.query)];
    let rows;
    for (const threads of [4, 2]) {
      const out = join(o.out, `threads-${threads}`);
      mkdirSync(out, { recursive: true });
      const now = await embed({ ...o, threads, out }, o.gguf, texts);
      for (const engine of ['llama.cpp', 'bfi']) say(timing(engine, threads, now[engine], texts.length));
      if (!rows) {
        rows = now;
        compare(rows, o.out, say);
      }
    }
    const { measured, failures } = await search(o, rows, spawn);
    say(`\n| search by | first of ${QUERIES} | first ten | MRR@10 |\n|---|---|---|---|`);
    for (const [name, m] of Object.entries(measured)) say(`| ${name} | ${m.first} | ${m.ten} | ${m.mrr.toFixed(3)} |`);
    if (failures.length) throw new Error(failures.join('; '));
    say('\n**PASS**');
  } catch (error) {
    say(`\n**FAIL** ${error.message}`);
    throw error;
  }
}

if (process.argv[1]?.endsWith('embed-retrieval.mjs')) {
  const text = { type: 'string' };
  const { values } = parseArgs({ options: { server: text, bfi: text, gguf: text, quality: text, tool: text, out: text } });
  await run(values);
}
