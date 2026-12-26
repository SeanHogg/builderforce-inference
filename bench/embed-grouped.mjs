// Whether the Qwen3-Embedding vectors are the same numbers with the weights in GGUF rows and in
// groups of 16 rows, at every thread count (bench/embed-grouped.sh makes the runs). Bench only.
//
//   node bench/embed-grouped.mjs DIR
//
// DIR holds <way>-<threads>.jsonl (embed_texts' rows) and .err (its stderr, with the script's
// "GROUPED <ggml type> <shape>" line per weight stored in groups).
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { END, INPUT_LIMIT, LIMITS, dot } from './embed-parity.mjs';

export const WAYS = ['gguf', 'groups', 'auto'];
export const THREADS = [1, 2, 4];
export const TEXT_COUNT = 28;
export const WIDTH = 1024;
/** The one run every other is held to. */
export const REFERENCE = 'gguf-1';

/** How many Q8_0 weights (ggml type 8) a run's stderr says are stored in groups. */
export const groupedWeights = (stderr) => (stderr.match(/^GROUPED 8 /gm) ?? []).length;

/** Exactly the same numbers: -0 is not 0. */
const identical = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((x, i) => Object.is(x, b[i]));

/** What makes a row of the reference unfit to be compared with. */
function faults({ ids, cut_tokens: cut, vector }) {
  const found = [];
  if (!(Array.isArray(ids) && ids.length > 0 && ids.length <= INPUT_LIMIT && ids.at(-1) === END)) found.push('its token ids are not a text that ends with the end token');
  if (!(Number.isInteger(cut) && cut >= 0)) found.push(`cut_tokens is ${cut}`);
  if (!(Array.isArray(vector) && vector.length === WIDTH && vector.every(Number.isFinite))) found.push(`the vector is not ${WIDTH} finite numbers`);
  else if (!(Math.abs(Math.sqrt(dot(vector, vector)) - 1) <= LIMITS.length)) found.push('the vector is not of length 1');
  return found;
}

/** `runs[name]` is `{ rows, grouped }`. Returns what failed and the report's lines. */
export function groupedVerdict(runs) {
  const failures = [];
  const lines = [];
  const reference = runs[REFERENCE]?.rows ?? [];
  if (reference.length !== TEXT_COUNT) failures.push(`${REFERENCE}: ${reference.length} rows, ${TEXT_COUNT} needed`);
  reference.forEach((row, i) => failures.push(...faults(row).map((why) => `${REFERENCE}, text ${i}: ${why}`)));
  if (!reference.some((r) => r.cut_tokens > 0)) failures.push(`${REFERENCE}: no text was cut, so the cuts compare nothing`);
  const distinct = new Set(reference.map((r) => JSON.stringify(r.vector))).size;
  if (distinct !== reference.length) failures.push(`${REFERENCE}: only ${distinct} different vectors for ${reference.length} texts`);

  for (const way of WAYS) {
    for (const threads of THREADS) {
      const name = `${way}-${threads}`;
      const run = runs[name];
      if (!run) {
        failures.push(`${name}: not run`);
        continue;
      }
      if (way === 'gguf' && run.grouped !== 0) failures.push(`${name}: ${run.grouped} weights in groups, none allowed`);
      if (way === 'groups' && !(run.grouped > 0)) failures.push(`${name}: no weight in groups on this CPU, so the comparison says nothing`);
      if (run.rows.length !== TEXT_COUNT) failures.push(`${name}: ${run.rows.length} rows, ${TEXT_COUNT} needed`);
      let same = 0;
      reference.forEach((r, i) => {
        const got = run.rows[i];
        const differs = [];
        if (!identical(got?.ids, r.ids)) differs.push('ids');
        if (got?.cut_tokens !== r.cut_tokens) differs.push('cut');
        if (!identical(got?.vector, r.vector)) differs.push('vector');
        if (differs.length) failures.push(`${name}, text ${i}: other ${differs.join(', ')} than ${REFERENCE}`);
        else same++;
      });
      const ms = run.rows.reduce((sum, r) => sum + r.ms, 0).toFixed(0);
      lines.push(`- ${name}: ${same} of ${TEXT_COUNT} texts as ${REFERENCE}; ${run.grouped} Q8_0 weights in groups; ${ms} ms`);
    }
  }
  return { failures, lines };
}

export function readRuns(dir) {
  const read = (file) => readFileSync(join(dir, file), 'utf8');
  return Object.fromEntries(WAYS.flatMap((way) => THREADS.map((threads) => {
    const name = `${way}-${threads}`;
    const rows = read(`${name}.jsonl`).trim().split('\n').map((line) => JSON.parse(line));
    return [name, { rows, grouped: groupedWeights(read(`${name}.err`)) }];
  })));
}

if (process.argv[1]?.endsWith('embed-grouped.mjs')) {
  const dir = process.argv[2];
  const { failures, lines } = groupedVerdict(readRuns(dir));
  const text = [`**${failures.length ? 'FAIL' : 'PASS'}**: GGUF rows against groups`, '', ...lines, '', ...failures.map((f) => `- ${f}`), ''].join('\n');
  writeFileSync(join(dir, 'results.md'), text);
  console.log(text);
  if (failures.length) process.exitCode = 1;
}
