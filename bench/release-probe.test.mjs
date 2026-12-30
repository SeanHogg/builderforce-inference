// Run: node --test bench/release-probe.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { runEngine } from './probe-engine.mjs';
import { KINDS, parseProbeArgs, probe, runFlags, sourceCommit, toMarkdown } from './release-probe.mjs';

test('arguments: a known kind, known models, and required ones among them', () => {
  const o = parseProbeArgs(['--kind', 'cli', '--bin', 'x', '--models', 'qwen3  llama', '--required', 'llama']);
  assert.deepEqual([o.models.map((m) => m.name), o.required], [['qwen3', 'llama'], ['llama']]);
  assert.throws(() => parseProbeArgs(['--kind', 'cli', '--bin', 'x', '--models', 'qwen3', '--required', 'llama']), /required but not in --models: llama/);
  assert.throws(() => parseProbeArgs(['--kind', 'app', '--bin', 'x', '--models', 'qwen3']), /--kind of cli, node, web/);
  assert.throws(() => parseProbeArgs(['--nope', 'x']), /unknown argument --nope/);
});

test('a model runs only when it exits 0 with text, whatever the kind of build', async () => {
  for (const kind of Object.keys(KINDS)) {
    const as = async (r) => (await probe({ kind, bin: 'b' }, 'a', '/m/a.gguf', async () => ({ err: '', seconds: 1, ...r }))).ran;
    assert.deepEqual([await as({ code: 0, out: ' Paris' }), await as({ code: 0, out: '\n' }), await as({ code: 1, out: 'x' }), await as({ code: null, out: 'x' })], [true, false, false, false], kind);
  }
});

test('regression: a CLI is run with --raw when its help lists it, an older one and the other kinds without', async () => {
  const argsWith = async (kind, help) => {
    const calls = [];
    const run = async (_exe, args) => {
      calls.push(args);
      return { code: 0, out: help, err: '', seconds: 1 };
    };
    const flags = await runFlags({ kind, bin: 'b' }, run);
    await probe({ kind, bin: 'b', flags }, 'a', 'a.gguf', run);
    return calls.map((args) => args.slice(kind === 'cli' ? 0 : 1));
  };
  const text = 'The capital of France is';
  const asked = ['run', '--help'];
  assert.deepEqual(await argsWith('cli', 'Options:\n      --metrics-json\n          Time it\n\n      --raw\n          As it is\n'), [asked, ['run', 'a.gguf', text, '--raw']]);
  assert.deepEqual(await argsWith('cli', 'Options:\n      --metrics-json\n          Raw numbers, --raw or not\n      --raw-size\n'), [asked, ['run', 'a.gguf', text]]);
  assert.deepEqual(await argsWith('node', '      --raw\n'), [['b', 'a.gguf', text]]);
});

test('a vendored build is refused when its SOURCE.json lists another hash', () => {
  const dir = mkdtempSync(join(tmpdir(), 'probe-test-'));
  try {
    assert.equal(sourceCommit(join(dir, 'bfi'), 'h'), null);
    mkdirSync(join(dir, 'threads'));
    writeFileSync(join(dir, 'SOURCE.json'), JSON.stringify({ commit: 'c', threadsCommit: 't', files: { 'w.wasm': 'h1', 'threads/w.wasm': 'h2' }, platforms: { x: { commit: 'p', sha256: 'h3' } } }));
    assert.deepEqual([sourceCommit(join(dir, 'w.wasm'), 'h1'), sourceCommit(join(dir, 'threads', 'w.wasm'), 'h2'), sourceCommit(join(dir, 'x.node'), 'h3')], ['c', 't', 'p']);
    assert.throws(() => sourceCommit(join(dir, 'w.wasm'), 'other'), /SOURCE\.json does not list/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('runEngine loads on the CPU and returns the answer, or the reasoning when that is all there is', async () => {
  const calls = [];
  const engine = (message) => ({
    create: async (o) => {
      calls.push(o.backend);
      return {
        load: async (chunks, bytes) => ({ arch: 'x', bytes }),
        chat: async (request) => {
          calls.push(JSON.parse(request).messages[0].content);
          return JSON.stringify({ choices: [{ message }] });
        },
      };
    },
  });
  assert.deepEqual(await runEngine(engine({ content: 'Paris' }), null, 5, 'Q'), { info: { arch: 'x', bytes: 5 }, text: 'Paris' });
  assert.equal((await runEngine(engine({ content: '', reasoning_content: 'Hm' }), null, 5, 'Q')).text, 'Hm');
  assert.deepEqual(calls, ['cpu', 'Q', 'cpu', 'Q']);
});

test('the report has the build, the text of a run and the error of a failure', () => {
  const md = toMarkdown(
    [
      { name: 'a', file: 'a.gguf', code: 0, stdout: 'Paris\n|x', stderr: 'loading', ran: true },
      { name: 'b', file: 'b.gguf', code: 1, stdout: '', stderr: 'loading b\nerror: missing tensor q', ran: false },
      { name: 'c', file: 'c.gguf', code: null, stdout: '', stderr: '', ran: false },
    ],
    { label: 't', kind: 'cli', hash: 'h1', commit: 'c1', required: ['a'] },
  );
  assert.match(md, /## t \(cli\)\n\nsha256 h1, built from c1\..*the text is not checked/);
  assert.match(md, /\| a \| a\.gguf \| yes \| ran \| 0 \| Paris \/x \| - \|/);
  assert.match(md, /\| b \| b\.gguf \| no \| DID NOT RUN \| 1 \| - \| error: missing tensor q \|/);
  assert.match(md, /\| c \| c\.gguf \| no \| DID NOT RUN \| killed \| - \| - \|/);
});
