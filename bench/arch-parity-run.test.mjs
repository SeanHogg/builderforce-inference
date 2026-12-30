// The running half of bench/arch-parity.mjs: which rows a run reports, and its exit code.
// Run: node --test bench/arch-parity-run.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { bfiRun, compareRun, failed, modelResults, runParity, withEveryRow } from './arch-parity.mjs';

const TOP = [{ id: 7, logprob: -0.1 }, { id: 8, logprob: -3 }];
const llama = (name) => ({ name, text: 'hi', prompt: [1, 2], generated: [7], steps: [{ id: 7, top: TOP }] });
const reference = { type: 'F32', steps: [{ id: 7, top: TOP.map((t) => ({ ...t, logprob: t.logprob + 0.1 })) }] };
const answer = { input: [1, 2], tokenized: [1, 2], generated: [7], forced: [{ argmax: 7, argmax_logprob: -0.1, logprobs: [-0.1, -3] }] };
const row = (name) => ({ ...compareRun(name, llama(name), answer, [], reference), controls: [], reference });
const options = { bfi: 'greedy_ids', n: 1 };

const collect = async (rows) => {
  const got = [];
  for await (const r of rows) got.push(r);
  return got;
};

/** Run `fn` with a directory that is gone afterwards. */
async function inDir(fn) {
  const dir = mkdtempSync(join(tmpdir(), 'arch-parity-test-'));
  try {
    return await fn(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test('regression: rows that were done stay when a later step fails, and the rest have no result', async () => {
  // regression: a request that timed out on one long prompt lost the model's other prompts.
  const rows = async function* () {
    yield { name: 'm/prose', verdict: 'identical' };
    throw new Error('/completion: no answer within 2700 s');
  };
  const got = await collect(withEveryRow(['m/prose', 'm/long', 'm/chat'], rows()));
  const none = (name) => ({ name, error: '/completion: no answer within 2700 s' });
  assert.deepEqual(got, [{ name: 'm/prose', verdict: 'identical' }, none('m/long'), none('m/chat')]);
  assert.ok(failed(none('m/long')), 'no result is not a pass');
});

test('regression: rows that end early without an error leave the rest without a result', async () => {
  const rows = async function* () {
    yield { name: 'm/prose' };
  };
  assert.deepEqual(await collect(withEveryRow(['m/prose', 'm/long'], rows())), [{ name: 'm/prose' }, { name: 'm/long', error: 'the run ended without this row' }]);
});

test('bfiRun: a killed, failed or wrongly fed greedy_ids is an error, never a row', async () => {
  const run = (r) => bfiRun(options, 'm.gguf', llama('prose'), async () => ({ code: 0, seconds: 3600, err: '', out: '', ...r }));
  const says = (change) => run({ out: `loading\n${JSON.stringify({ ...answer, ...change })}\n` });
  assert.deepEqual(await says({}), answer);
  await assert.rejects(run({ code: null, out: JSON.stringify(answer) }), /greedy_ids was killed after 3600 s \(at most 3600\)/);
  await assert.rejects(run({ code: 1, err: 'no such file' }), /greedy_ids exited 1: no such file/);
  await assert.rejects(says({ input: [1, 3] }), /greedy_ids ran on another prompt: token 1 is 3, given 2/);
  await assert.rejects(says({ input: [1] }), /another prompt: token 1 is undefined/);
  await assert.rejects(says({ generated: [] }), /gave 0 ids and 1 forced steps, 1 asked for/);
});

test('modelResults: a killed greedy_ids loses its own row only', async () => {
  const prompts = [{ name: 'prose' }, { name: 'long' }];
  const tools = {
    llamaRuns: async () => prompts.map((p) => llama(p.name)),
    controlRuns: async () => [],
    referenceRun: async () => ({ type: 'F32', steps: prompts.map(() => reference.steps) }),
    bfiRun: (o, gguf, l) => bfiRun(o, gguf, l, async () => (l.name === 'prose' ? { code: null, seconds: 5 } : { code: 0, out: JSON.stringify(answer) })),
  };
  const [killed, done] = await collect(modelResults(options, 'm', 'm.gguf', prompts, '.', tools));
  assert.deepEqual([killed.name, done.name, done.verdict], ['m/prose', 'm/long', 'identical']);
  assert.match(killed.error, /was killed after 5 s/);
});

test('regression: every llama.cpp run of GLM 4.7 Flash is without repacked weights, and of no other model', async () => {
  // regression: llama-server aborted on a CPU with AMX.
  const argsOf = async (model) => {
    const seen = [];
    const tool = (answers) => async (o) => {
      seen.push(o.llamaArgs);
      return answers;
    };
    const tools = { llamaRuns: tool([]), controlRuns: tool([]), referenceRun: tool({}) };
    await collect(modelResults(options, model, 'm.gguf', [{ name: 'prose' }], '.', tools));
    return seen;
  };
  assert.deepEqual(await argsOf('deepseek2-glm-first3'), Array(3).fill(['--no-repack']));
  for (const model of ['deepseek2-lite-first3', 'glm4moe-first3', 'my-own-file']) assert.deepEqual(await argsOf(model), [[], [], []], model);
});

test('the saved ratios say which flags every run of a model had', () =>
  inDir(async (out) => {
    const model = [['deepseek2-glm-first3', 'a.gguf'], ['m', 'm.gguf']];
    await runParity({ model, prompts: ['prose'], n: 1, out }, async function* () {});
    const { meta } = JSON.parse(readFileSync(join(out, 'ratios.json'), 'utf8'));
    assert.deepEqual(meta.llamaArgs, { 'deepseek2-glm-first3': ['--no-repack'], m: [] });
  }));

test('runParity passes only when every expected row did', () =>
  inDir(async (out) => {
    const run = (rowsOf) => runParity({ model: [['m', 'm.gguf']], prompts: ['prose', 'long'], n: 1, out }, rowsOf);
    const report = () => readFileSync(join(out, 'results.md'), 'utf8');
    const rows = (...results) => async function* () {
      yield* results;
    };
    assert.equal(await run(rows(row('m/prose'), row('m/long'))), true);
    assert.equal(await run(rows(row('m/prose'))), false);
    assert.match(report(), /\| m\/prose \| identical \|[^]*\| m\/long \| NO RESULT: the run ended without this row \|/);
    assert.equal(await run(rows(row('m/prose'), { ...row('m/long'), tokenizerEqual: false })), false);
  }));

test('regression: a run stopped halfway has already reported the rows it did not get to', () =>
  inDir(async (out) => {
    // regression: the job's time limit left no trace of the rows that were still to come.
    const seen = [];
    const rowsOf = async function* () {
      seen.push(readFileSync(join(out, 'results.md'), 'utf8'));
      yield row('m/prose');
      seen.push(readFileSync(join(out, 'results.md'), 'utf8'));
    };
    await runParity({ model: [['m', 'm.gguf']], prompts: ['prose', 'long'], n: 1, out }, rowsOf);
    const stopped = (name) => new RegExp(`\\| ${name} \\| NO RESULT: the run was stopped before this row was done \\|`);
    for (const name of ['m/prose', 'm/long']) assert.match(seen[0], stopped(name));
    assert.match(seen[1], /\| m\/prose \| identical \|/);
    assert.match(seen[1], stopped('m/long'));
  }));

test('the script exits 1 when llama-server does not start, with a row that says so', () =>
  inDir((out) => {
    const script = join(dirname(fileURLToPath(import.meta.url)), 'arch-parity.mjs');
    const { status, stderr } = spawnSync(process.execPath, [script, '--server', join(out, 'absent'), '--bfi', 'absent', '--model', 'm=m.gguf', '--prompts', 'prose', '--out', out], { encoding: 'utf8', timeout: 60_000 });
    assert.equal(status, 1, stderr);
    assert.match(stderr, /no result: m\/prose/);
    assert.match(readFileSync(join(out, 'results.md'), 'utf8'), /\| m\/prose \| NO RESULT: llama-server did not start/);
  }));
