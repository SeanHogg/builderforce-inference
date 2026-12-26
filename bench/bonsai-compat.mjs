// Whether this revision embeds with Bonsai 4B (1-bit) as BASE_SHA did, so that vectors stored
// under the r2 recipe stay usable (.github/workflows/bonsai-compat.yml).
//
//   node bench/bonsai-compat.mjs --current EXE --base EXE --models DIR --threads N --out DIR
//       --current-sha SHA --base-sha SHA
//
// EXE is bfi-runtime's bonsai_compat example, built from each revision. The gate fails unless the
// two are different files and the two SHAs are different full commit ids. Both embed every text of
// embed-parity-texts.mjs, and every vector must have length 1. DIR of --out gets current.jsonl, base.jsonl, summary.json and
// results.md, whether the gate passes or not.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';

import { LIMITS, cosine, dot } from './embed-parity.mjs';
import { TEXTS } from './embed-parity-texts.mjs';
import { spawnCapture } from './engines-bench.mjs';
import { fetchModel } from './models.mjs';

/** The model, pinned by Hugging Face revision, SHA256 and size. */
export const BONSAI = {
  repo: 'prism-ml/Bonsai-4B-gguf',
  rev: '78f2c2bacd0904ffaba24b4873ed975e5818354a',
  file: 'Bonsai-4B-Q1_0.gguf',
  sha256: '4524b3f997f0f06444e568d1f26e2efd69effa3218c7ad3047432fb171e42168',
  bytes: 572270624,
};

/** The width of a Bonsai 4B vector. */
export const DIMENSIONS = 2560;
/** The least cosine between the two revisions' vectors of a text. Do not change it to make a run pass. */
export const LEAST_COSINE = 0.9999;
const SIDES = ['current', 'base'];
/** For one revision's run; both together must end before the job's timeout, to leave a summary. */
const RUN_LIMIT_MS = 150 * 60_000;

/** The model's file in `dir`; throws unless it has the pinned hash and size. */
export async function fetchBonsai(dir, { model = BONSAI, download } = {}) {
  const path = await fetchModel(model, dir, download);
  const { size } = statSync(path);
  if (size !== model.bytes) throw new Error(`${path} has ${size} bytes, not ${model.bytes}`);
  return path;
}

/** The rows of a JSON Lines file's text; null for a line that is not JSON (a run cut short). */
export const parseRows = (text) =>
  text.split('\n').filter((line) => line.trim()).map((line) => {
    try {
      return JSON.parse(line);
    } catch {
      return null;
    }
  });

/** Why `row` is no vector of `text`, or null when it is one. */
function fault(row, text, dimensions) {
  if (!row) return 'no row';
  if (row.text !== text) return 'the row is of another text';
  if (!(Number.isInteger(row.tokens) && row.tokens > 0)) return `the token count is ${row.tokens}`;
  if (!Array.isArray(row.vector) || row.vector.length !== dimensions) return `the vector has ${row.vector?.length ?? 'no'} dimensions, not ${dimensions}`;
  if (!row.vector.every(Number.isFinite)) return 'the vector has a value that is not finite';
  // The cosine takes no notice of a vector's length, and stored vectors are of length 1.
  const length = Math.sqrt(dot(row.vector, row.vector));
  if (!(Math.abs(length - 1) <= LIMITS.length)) return `the vector's length is ${length}`;
  return null;
}

const isFile = (path) => Boolean(path && statSync(path, { throwIfNoEntry: false })?.isFile());

/** Why the run's two sides are not two known revisions, each with its own executable. */
export function identityFaults(o) {
  const faults = [];
  for (const side of SIDES) {
    const sha = o[`${side}-sha`];
    if (!/^[0-9a-f]{40}$/.test(sha ?? '')) faults.push(`${side}: ${sha ?? 'no SHA'} is not a full commit SHA`);
    if (!isFile(o[side])) faults.push(`${side}: ${o[side]} is not an executable file`);
  }
  if (o['current-sha'] === o['base-sha']) faults.push('current and base have the same SHA');
  if (resolve(o.current) === resolve(o.base)) faults.push('current and base are the same executable');
  return faults;
}

/** One row per text of `texts` (`{ name, text }`), and what stops the gate. */
export function verdict(texts, sides, dimensions = DIMENSIONS) {
  const failures = [];
  for (const side of SIDES) {
    if (sides[side].length > texts.length) failures.push(`${side}: ${sides[side].length} rows for ${texts.length} texts`);
  }
  const rows = texts.map(({ name, text }, i) => {
    const faults = SIDES.map((side) => [side, fault(sides[side][i], text, dimensions)]).filter(([, why]) => why);
    failures.push(...faults.map(([side, why]) => `${name}: ${side}: ${why}`));
    const [current, base] = SIDES.map((side) => sides[side][i]);
    const row = { name, currentTokens: current?.tokens ?? null, baseTokens: base?.tokens ?? null, cosine: null };
    if (faults.length) return row;
    if (current.tokens !== base.tokens) failures.push(`${name}: current read ${current.tokens} tokens, base ${base.tokens}`);
    const found = cosine(current.vector, base.vector);
    if (!(found >= LEAST_COSINE)) failures.push(`${name}: cosine ${found.toFixed(8)}, at least ${LEAST_COSINE} needed`);
    row.cosine = Number.isFinite(found) ? found : null;
    return row;
  });
  const measured = rows.map((r) => r.cosine).filter((c) => c !== null);
  return { rows, least: measured.length ? Math.min(...measured) : null, failures };
}

/** The CPU as lscpu names it, or as Node does where there is no lscpu. */
export function cpuInfo() {
  try {
    const text = execFileSync('lscpu', { encoding: 'utf8' });
    return text.split('\n').filter((l) => /^\s*(Architecture|CPU\(s\)|Vendor ID|Model name|Thread|Core|Socket|Flags)/.test(l)).map((l) => l.trim().replace(/\s+/g, ' ')).join('; ');
  } catch {
    return `${process.arch}; ${cpus().length} x ${cpus()[0]?.model ?? 'unknown'}`;
  }
}

export function markdown({ failures, rows, least, arch, cpu, threads, currentSha, baseSha }) {
  const shown = (x) => x ?? 'n/a';
  return [
    `**${failures.length ? 'FAIL' : 'PASS'}** (${arch}): Bonsai 4B vectors of ${currentSha} against ${baseSha}, ${rows.length} texts. Least cosine ${least === null ? 'n/a' : least.toFixed(8)}, at least ${LEAST_COSINE} needed.`,
    '',
    `${threads} threads requested. CPU: ${cpu}`,
    '',
    ...failures.map((f) => `- ${f}`),
    '',
    '| text | current tokens | base tokens | cosine |',
    '|---|---|---|---|',
    ...rows.map((r) => `| ${r.name} | ${shown(r.currentTokens)} | ${shown(r.baseTokens)} | ${r.cosine === null ? 'n/a' : r.cosine.toFixed(8)} |`),
    '',
  ].join('\n');
}

/** `value` (a number, or a string of digits) as a thread count; throws unless it is a positive
 *  safe integer. */
export function threadCount(value) {
  const count = typeof value === 'string' && /^\d+$/.test(value) ? Number(value) : value;
  if (!(Number.isSafeInteger(count) && count > 0)) throw new Error(`--threads needs a positive safe integer, not ${value}`);
  return count;
}

/** Download, embed with both revisions, compare and write `o.out`. A step that fails is a failure
 *  in the summary, not a throw; a bad `o.threads` throws before anything is done. */
export async function run(o, { fetch = fetchBonsai, spawn = spawnCapture } = {}) {
  const threads = threadCount(o.threads);
  const [out, models] = [resolve(o.out), resolve(o.models)];
  mkdirSync(out, { recursive: true });
  mkdirSync(models, { recursive: true });
  const texts = join(out, 'texts.json');
  writeFileSync(texts, JSON.stringify(TEXTS.map((t) => t.text)));
  const made = Object.fromEntries(SIDES.map((side) => [side, join(out, `${side}.jsonl`)]));
  for (const file of Object.values(made)) rmSync(file, { force: true });
  const errors = [];
  try {
    const gguf = await fetch(models);
    // bonsai_compat sizes no pool of its own, at BASE_SHA either: rayon reads only its own variable.
    const env = { ...process.env, BFI_THREADS: String(threads), RAYON_NUM_THREADS: String(threads) };
    for (const side of SIDES) {
      const r = await spawn(o[side], [gguf, texts, made[side]], env, RUN_LIMIT_MS);
      if (r.code !== 0) errors.push(`${side}: bonsai_compat exited ${r.code}: ${r.err.trim().slice(-400)}`);
    }
  } catch (e) {
    errors.push(e.message);
  }
  const rows = Object.fromEntries(SIDES.map((side) => [side, existsSync(made[side]) ? parseRows(readFileSync(made[side], 'utf8')) : []]));
  const result = verdict(TEXTS, rows);
  const summary = {
    model: BONSAI,
    limit: LEAST_COSINE,
    arch: process.arch,
    cpu: cpuInfo(),
    threads,
    currentSha: o['current-sha'] ?? 'unknown',
    baseSha: o['base-sha'] ?? 'unknown',
    ...result,
    failures: [...errors, ...identityFaults(o), ...result.failures],
  };
  writeFileSync(join(out, 'summary.json'), JSON.stringify(summary, null, 2));
  writeFileSync(join(out, 'results.md'), markdown(summary));
  return summary;
}

if (process.argv[1]?.endsWith('bonsai-compat.mjs')) {
  const text = { type: 'string' };
  const { values } = parseArgs({ options: { current: text, base: text, models: text, threads: text, out: text, 'current-sha': text, 'base-sha': text } });
  for (const name of ['current', 'base', 'models', 'out']) if (!values[name]) throw new Error(`--${name} is needed`);
  const summary = await run(values);
  console.log(markdown(summary));
  if (summary.failures.length) process.exitCode = 1;
}
