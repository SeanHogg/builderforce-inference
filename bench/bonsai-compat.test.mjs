// Run: node --test bench/bonsai-compat.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { DIMENSIONS, LEAST_COSINE, fetchBonsai, identityFaults, markdown, parseRows, run, threadCount, verdict } from './bonsai-compat.mjs';
import { TEXTS } from './embed-parity-texts.mjs';

const texts = [{ name: 'a', text: 'x' }, { name: 'b', text: 'y' }];
/** The unit vector at `angle` in a plane. */
const at = (angle) => [Math.cos(angle), Math.sin(angle)];
const row = (text, change = {}) => ({ text, tokens: 3, vector: at(0), ...change });
const good = () => [row('x'), row('y')];
const judged = (current, base = good()) => verdict(texts, { current, base }, 2);
const failures = (current, base) => judged(current, base).failures.join('; ');
const scratch = (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'bonsai-compat-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
};

test('the gate takes all 28 texts, at a cosine of at least 0.9999', () => {
  assert.equal(TEXTS.length, 28);
  assert.equal(LEAST_COSINE, 0.9999);
  assert.equal(DIMENSIONS, 2560);
});

test('equal vectors pass, and the least cosine is reported', () => {
  const result = judged([row('x', { vector: at(0.01) }), row('y')]);
  assert.deepEqual(result.failures, []);
  assert.ok(Math.abs(result.least - Math.cos(0.01)) < 1e-12);
});

test('a cosine under the limit fails', () => {
  assert.match(failures([row('x', { vector: at(0.02) }), row('y')]), /^a: cosine 0\.99980001, at least 0\.9999 needed$/);
  assert.match(failures([row('x', { vector: [0, 0] }), row('y')]), /a: current: the vector's length is 0/);
});

test('regression: a scaled vector fails though its cosine is 1', () => {
  const scaled = (by) => [row('x', { vector: [by, 0] }), row('y')];
  for (const by of [2, 0.5, 1.0002, 0.9998]) {
    assert.match(failures(scaled(by)), /a: current: the vector's length is/);
    // the same scale in both revisions must not pass for agreeing
    assert.match(failures(scaled(by), scaled(by)), /a: base: the vector's length is/);
  }
  for (const by of [1.00005, 0.99995]) assert.deepEqual(judged(scaled(by)).failures, []);
});

test('regression: the two sides need distinct full SHAs and distinct executable files', (t) => {
  const dir = scratch(t);
  const [current, base] = [join(dir, 'current'), join(dir, 'base')];
  for (const file of [current, base]) writeFileSync(file, '');
  const good = { current, base, 'current-sha': 'a'.repeat(40), 'base-sha': 'b'.repeat(40) };
  const faults = (change) => identityFaults({ ...good, ...change }).join('; ');
  assert.equal(faults({}), '');
  for (const sha of [undefined, '', 'unknown', 'abc1234', 'g'.repeat(40), 'a'.repeat(41)]) {
    assert.match(faults({ 'current-sha': sha }), /current: .* is not a full commit SHA/);
    assert.match(faults({ 'base-sha': sha }), /base: .* is not a full commit SHA/);
  }
  assert.equal(faults({ 'base-sha': good['current-sha'] }), 'current and base have the same SHA');
  assert.equal(faults({ base: join(dir, '.', 'current') }), 'current and base are the same executable');
  assert.match(faults({ base: join(dir, 'none') }), /base: .*none is not an executable file/);
  assert.match(faults({ current: dir }), /current: .* is not an executable file/);
});

test('a run of all 28 texts passes, with both thread variables set', async (t) => {
  const dir = scratch(t);
  const [current, base] = [join(dir, 'current'), join(dir, 'base')];
  for (const file of [current, base]) writeFileSync(file, '');
  const vector = Array.from({ length: DIMENSIONS }, (_, i) => (i ? 0 : 1));
  const spawned = [];
  const spawn = async (exe, [, given, made], env) => {
    spawned.push({ exe, bfi: env.BFI_THREADS, rayon: env.RAYON_NUM_THREADS });
    const rows = JSON.parse(readFileSync(given, 'utf8')).map((text) => JSON.stringify({ text, tokens: 1, vector }));
    writeFileSync(made, `${rows.join('\n')}\n`);
    return { code: 0, err: '' };
  };
  const o = { current, base, 'current-sha': 'a'.repeat(40), 'base-sha': 'b'.repeat(40), models: join(dir, 'm'), threads: '4', out: join(dir, 'out') };
  const summary = await run(o, { fetch: async () => 'model.gguf', spawn });
  assert.deepEqual(summary.failures, []);
  assert.equal(summary.rows.length, 28);
  assert.equal(summary.least, 1);
  assert.deepEqual(spawned, [current, base].map((exe) => ({ exe, bfi: '4', rayon: '4' })));
  assert.match(readFileSync(join(dir, 'out', 'results.md'), 'utf8'), /^\*\*PASS\*\*/);
});

test('missing, extra and reordered rows fail', () => {
  assert.equal(failures([row('x')]), 'b: current: no row');
  assert.equal(failures(good(), []), 'a: base: no row; b: base: no row');
  assert.match(failures([...good(), row('z')]), /current: 3 rows for 2 texts/);
  assert.match(failures([row('y'), row('x')]), /a: current: the row is of another text/);
  // both revisions in the same wrong order must not pass for agreeing
  assert.match(failures([row('y'), row('x')], [row('y'), row('x')]), /another text/);
});

test('unequal token counts, wrong dimensions and values that are not finite fail', () => {
  assert.equal(failures([row('x', { tokens: 4 }), row('y')]), 'a: current read 4 tokens, base 3');
  assert.match(failures([row('x', { tokens: 0 }), row('y')]), /the token count is 0/);
  assert.match(failures([row('x', { vector: [1] }), row('y')]), /1 dimensions, not 2/);
  const wide = [row('x', { vector: [1, 0, 0] }), row('y')];
  assert.match(failures(wide, wide), /3 dimensions, not 2/);
  for (const value of [null, NaN, Infinity]) {
    const result = judged([row('x', { vector: [1, value] }), row('y')]);
    assert.match(result.failures.join(), /not finite/);
    assert.equal(result.rows[0].cosine, null);
  }
});

test('a line that was cut short is no row', () => {
  assert.deepEqual(parseRows('{"tokens":1}\n{"tok'), [{ tokens: 1 }, null]);
  assert.deepEqual(parseRows(''), []);
});

test('the report says FAIL with its reasons', () => {
  const said = markdown({ ...judged([row('x')]), arch: 'arm64', cpu: 'c', threads: 4, currentSha: 's1', baseSha: 's2' });
  assert.match(said, /^\*\*FAIL\*\* \(arm64\)/);
  assert.match(said, /- b: current: no row/);
  assert.match(said, /\| b \| n\/a \| 3 \| n\/a \|/);
});

test('a thread count is a positive safe integer', () => {
  for (const [value, count] of [[1, 1], ['4', 4], [Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER]]) {
    assert.equal(threadCount(value), count);
  }
  const bad = [undefined, null, true, '', ' ', 'four', 0, '0', -1, '-1', 1.5, '1.5', NaN, Infinity, 2 ** 53, '9007199254740992'];
  for (const value of bad) assert.throws(() => threadCount(value), /--threads needs a positive safe integer/, String(value));
});

test('regression: run refuses a bad thread count before it does anything', async (t) => {
  const dir = scratch(t);
  const [out, models] = [join(dir, 'out'), join(dir, 'models')];
  const never = async () => assert.fail('nothing may be fetched or spawned');
  for (const threads of [1.5, 0, -2, 2 ** 53]) {
    await assert.rejects(run({ current: 'new', base: 'old', models, threads, out }, { fetch: never, spawn: never }), /--threads needs/);
  }
  assert.ok(!existsSync(out) && !existsSync(models));
});

test('regression: the command line refuses a bad thread count', (t) => {
  const dir = scratch(t);
  const script = fileURLToPath(new URL('./bonsai-compat.mjs', import.meta.url));
  const needed = ['--current', 'new', '--base', 'old', '--models', join(dir, 'm'), '--out', join(dir, 'out')];
  for (const threads of [[], ['--threads=1.5'], ['--threads=0'], ['--threads=-1'], ['--threads=9007199254740992']]) {
    const r = spawnSync(process.execPath, [script, ...needed, ...threads], { encoding: 'utf8', timeout: 30_000 });
    assert.equal(r.status, 1, threads.join());
    assert.match(r.stderr, /--threads needs a positive safe integer/);
  }
  assert.ok(!existsSync(join(dir, 'out')));
});

test('regression: the report calls the thread count the one requested', () => {
  const said = markdown({ ...judged(good()), arch: 'arm64', cpu: 'c', threads: 4, currentSha: 's1', baseSha: 's2' });
  assert.match(said, /^4 threads requested\. CPU: c$/m);
});

test('the download is held to its hash and its size', async (t) => {
  const dir = scratch(t);
  const model = { repo: 'r', rev: 'v', file: 'm.gguf', sha256: createHash('sha256').update('abc').digest('hex'), bytes: 3 };
  let downloads = 0;
  const download = (url, path) => {
    downloads += 1;
    writeFileSync(path, 'abc');
  };
  assert.equal(await fetchBonsai(dir, { model, download }), join(dir, 'm.gguf'));
  assert.equal(downloads, 1);
  await assert.rejects(fetchBonsai(dir, { model: { ...model, bytes: 4 }, download }), /3 bytes, not 4/);
  await assert.rejects(fetchBonsai(dir, { model: { ...model, sha256: '0' }, download }), /has SHA256/);
});

test('a run that fails still leaves its vectors and a summary', async (t) => {
  const dir = scratch(t);
  const [out, models] = [join(dir, 'out'), join(dir, 'models')];
  const vector = Array.from({ length: DIMENSIONS }, (_, i) => (i ? 0 : 1));
  let fetched = 0;
  const fetch = async () => {
    fetched += 1;
    return 'model.gguf';
  };
  // Each revision writes its first row; the current one then dies.
  const spawn = async (exe, [, given, made]) => {
    const [text] = JSON.parse(readFileSync(given, 'utf8'));
    writeFileSync(made, `${JSON.stringify({ text, tokens: 1, vector })}\n`);
    return { code: exe === 'new' ? 1 : 0, err: 'out of memory' };
  };
  const summary = await run({ current: 'new', base: 'old', models, threads: '2', out }, { fetch, spawn });
  assert.equal(fetched, 1);
  assert.match(summary.failures[0], /current: bonsai_compat exited 1: out of memory/);
  assert.equal(summary.rows[0].cosine, 1);
  assert.equal(summary.threads, 2);
  assert.ok(summary.cpu);
  for (const file of ['current.jsonl', 'base.jsonl', 'summary.json', 'results.md']) assert.ok(existsSync(join(out, file)), file);
});

test('a download that fails still leaves a summary', async (t) => {
  const dir = scratch(t);
  const fetch = async () => {
    throw new Error('no network');
  };
  const summary = await run({ current: 'new', base: 'old', models: join(dir, 'm'), threads: '2', out: join(dir, 'out') }, { fetch });
  assert.equal(summary.failures[0], 'no network');
  assert.equal(summary.least, null);
  assert.equal(JSON.parse(readFileSync(join(dir, 'out', 'summary.json'), 'utf8')).failures[0], 'no network');
});

test('regression: the released r4 recipe remains the baseline on both CPU architectures', () => {
  const workflow = readFileSync(new URL('../.github/workflows/bonsai-compat.yml', import.meta.url), 'utf8');
  assert.match(workflow, /BASE_SHA: 194ced52da6f76f2fc5f475ddb7391bc64fd34e3\s/);
  for (const arch of ['x64', 'arm64']) assert.ok(workflow.includes('arch: ' + arch + ','));
  assert.ok(workflow.includes('ref: ${{ env.BASE_SHA }}'));
  assert.ok(workflow.includes('--base base/target/release/examples/bonsai_compat'));
});
