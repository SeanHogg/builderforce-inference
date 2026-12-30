// Run: node --test bench/models.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { readHeader, writeHeader } from './gguf-head.mjs';
import { MODELS, fetchModel, llamaArgsOf, pickModels } from './models.mjs';

test('every model has a unique name and hash, and is pinned by revision and hash', () => {
  for (const key of ['name', 'sha256']) assert.equal(new Set(MODELS.map((m) => m[key])).size, MODELS.length, key);
  for (const m of MODELS) assert.ok(/^[0-9a-f]{40}$/.test(m.rev) && /^[0-9a-f]{64}$/.test(m.sha256), m.name);
});

test('pickModels keeps the order asked for and names an unknown model', () => {
  assert.deepEqual(pickModels(['phi3', 'llama']).map((m) => m.name), ['phi3', 'llama']);
  assert.throws(() => pickModels(['phi4']), /no model phi4; known: qwen3, llama/);
  assert.throws(() => pickModels([]), /no model named/);
});

test('fetchModel downloads a missing file once and refuses one with another hash', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'models-test-'));
  const urls = [];
  const download = (url, path) => {
    urls.push(url);
    writeFileSync(path, 'abc');
  };
  const model = { repo: 'o/r', rev: 'v1', file: 'm.gguf', sha256: 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad' };
  try {
    assert.equal(await fetchModel(model, dir, download), join(dir, 'm.gguf'));
    await fetchModel(model, dir, download);
    assert.deepEqual(urls, ['https://huggingface.co/o/r/resolve/v1/m.gguf']);
    await assert.rejects(fetchModel({ ...model, sha256: '0' }, dir, download), /has SHA256 ba7816bf.*, not 0/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a model with blocks is cut from a verified download, outside the cached directory', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'models-test-'));
  const u32 = (x) => Buffer.from(Uint32Array.of(x).buffer);
  const whole = writeHeader({
    version: 3,
    meta: [
      { key: 'general.architecture', type: 8, raw: Buffer.concat([Buffer.from(BigUint64Array.of(3n).buffer), Buffer.from('toy')]) },
      { key: 'toy.block_count', type: 4, raw: u32(3) },
    ],
    tensors: ['blk.0.a', 'blk.1.a', 'blk.2.a'].map((name, i) => ({ name, dims: [8], type: 0, offset: i * 32 })),
  });
  const file = Buffer.concat([whole, Buffer.alloc((32 - (whole.length % 32)) % 32), Buffer.alloc(96, 7)]);
  const model = { repo: 'o/r', rev: 'v1', file: 'm.gguf', sha256: createHash('sha256').update(file).digest('hex'), blocks: 2 };
  try {
    const cached = join(dir, 'models');
    const path = await fetchModel(model, cached, (_, to) => writeFileSync(to, file));
    assert.equal(path, join(`${cached}-cut`, 'first2-m.gguf'));
    assert.deepEqual(readHeader(readFileSync(path)).tensors.map((t) => t.name), ['blk.0.a', 'blk.1.a']);
    await assert.rejects(fetchModel({ ...model, sha256: '0' }, cached, (_, to) => writeFileSync(to, file)), /not 0/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('every cut deepseek2 names its gating, and the lite one that it has no q_lora_rank', () => {
  const says = Object.fromEntries(MODELS.filter((m) => m.name.startsWith('deepseek2')).map((m) => [m.name, m.blocks && m.says]));
  assert.deepEqual(says, {
    'deepseek2-glm-first3': { 'deepseek2.expert_gating_func': 2 },
    'deepseek2-lite-first3': { 'deepseek2.attention.q_lora_rank': 0, 'deepseek2.expert_gating_func': 1 },
  });
});

test('only GLM 4.7 Flash has flags of its own for llama-server', () => {
  const own = MODELS.filter((m) => llamaArgsOf(m.name).length).map((m) => [m.name, llamaArgsOf(m.name)]);
  assert.deepEqual(own, [['deepseek2-glm-first3', ['--no-repack']]]);
  assert.deepEqual(llamaArgsOf('my-own-file'), []);
});

test('every model with ranges has a job of its own in arch-parity.yml', () => {
  const jobs = readFileSync(new URL('../.github/workflows/arch-parity.yml', import.meta.url), 'utf8');
  for (const { name } of MODELS.filter((m) => m.ranges)) assert.ok(jobs.includes(`{ name: arch-parity-${name}, models: ${name} }`), name);
});

/** A model of two blocks, as `open` gives a published file. */
function publishedToy() {
  const name = Buffer.from('\x03\0\0\0\0\0\0\0toy');
  const head = writeHeader({
    version: 3,
    meta: [{ key: 'general.architecture', type: 8, raw: name }, { key: 'toy.block_count', type: 4, raw: Buffer.from([2, 0, 0, 0]) }],
    tensors: [{ name: 'blk.0.a', dims: [8], type: 0, offset: 0 }, { name: 'blk.1.a', dims: [8], type: 0, offset: 32 }],
  });
  const bytes = Buffer.concat([head, Buffer.alloc(32 - (head.length % 32)), Buffer.alloc(64, 7)]);
  return { size: bytes.length, read: (at, length) => bytes.subarray(at, at + length) };
}

test('a model with ranges is cut out of the published file, never downloaded whole, and held to the hash of its cut', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'models-test-'));
  const said = t.mock.method(console, 'error', () => {});
  const opened = [];
  const model = { repo: 'o/r', rev: 'v1', file: 'm.gguf', sha256: 'f'.repeat(64), blocks: 1, ranges: true };
  const fetch = (row) => fetchModel(row, join(dir, 'models'), () => assert.fail('downloaded whole'), (...args) => {
    opened.push(args);
    return publishedToy();
  });
  try {
    const path = await fetch(model);
    assert.deepEqual(opened, [['https://huggingface.co/o/r/resolve/v1/m.gguf', model.sha256]]);
    assert.deepEqual(readHeader(readFileSync(path)).tensors.map((x) => x.name), ['blk.0.a']);
    const cutSha256 = createHash('sha256').update(readFileSync(path)).digest('hex');
    assert.match(said.mock.calls[0].arguments[0], new RegExp(`^::warning .*not pinned: add cutSha256 '${cutSha256}'`));
    await fetch({ ...model, cutSha256 });
    assert.equal(said.mock.callCount(), 1, 'a pinned cut has no warning');
    await assert.rejects(fetch({ ...model, cutSha256: '0' }), /has SHA256 .*, not 0/);
    const { meta } = readHeader(readFileSync(await fetch({ ...model, says: { 'toy.gating': 2 } })));
    assert.deepEqual([meta.at(-1).key, meta.at(-1).raw.readUInt32LE()], ['toy.gating', 2], 'what its row says is in the cut');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
