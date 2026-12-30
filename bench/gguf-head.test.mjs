// Run: node --test bench/gguf-head.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { cutGguf, cutMeta, cutRead, readHeader, writeHeader } from './gguf-head.mjs';

const u32 = (x) => Buffer.from(Uint32Array.of(x).buffer);
const string = (s) => Buffer.concat([Buffer.from(BigUint64Array.of(BigInt(s.length)).buffer), Buffer.from(s)]);
const strings = (key, list) => ({ key, type: 9, of: 8, items: list.map(string) });
const text = (m) => m.items.map((s) => s.subarray(8).toString());

// Four blocks of one tensor each, an embedding before them and an output after; a tensor's bytes
// are all its number, and 40 bytes long, so there is padding between them.
const names = ['token_embd.weight', 'blk.0.a', 'blk.1.a', 'blk.2.a', 'blk.3.a', 'output.weight'];
const model = () => {
  const head = writeHeader({
    version: 3,
    meta: [
      { key: 'general.architecture', type: 8, raw: string('toy') },
      { key: 'toy.block_count', type: 4, raw: u32(4) },
      { key: 'toy.per_block', type: 9, of: 4, items: [5, 6, 7, 8].map(u32) },
      { key: 'toy.sections', type: 9, of: 4, items: [1, 2, 3].map(u32) },
      strings('fold.names', ['output.weight', 'blk.0.a', 'blk.3.a']),
      strings('tokenizer.ggml.tokens', ['blk.3.a', 'b', 'c', 'd']),
    ],
    tensors: names.map((name, i) => ({ name, dims: [10], type: 0, offset: i * 64 })),
  });
  const pad = Buffer.alloc((32 - (head.length % 32)) % 32);
  const data = names.map((_, i) => Buffer.concat([Buffer.alloc(40, i + 1), Buffer.alloc(24)]));
  return Buffer.concat([head, pad, ...data]).subarray(0, -24); // no padding after the last tensor
};

function cut(blocks) {
  const dir = mkdtempSync(join(tmpdir(), 'gguf-head-test-'));
  try {
    const [source, target] = [join(dir, 'in.gguf'), join(dir, 'out.gguf')];
    writeFileSync(source, model());
    cutGguf(source, model().length, target, blocks);
    return readFileSync(target);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test('a cut file has the first blocks and the tensors outside the blocks, with their own bytes', () => {
  const out = cut(2);
  const { tensors, end } = readHeader(out);
  assert.deepEqual(tensors.map((t) => t.name), ['token_embd.weight', 'blk.0.a', 'blk.1.a', 'output.weight']);
  const data = Math.ceil(end / 32) * 32;
  for (const t of tensors) {
    assert.equal(t.offset % 32, 0, t.name);
    assert.deepEqual([...new Set(out.subarray(data + t.offset, data + t.offset + 40))], [names.indexOf(t.name) + 1], t.name);
  }
  assert.equal(out.length, data + 4 * 64, 'padded to the end');
});

test('the metadata counts the kept blocks and names no tensor of another', () => {
  const meta = Object.fromEntries(readHeader(cut(2)).meta.map((m) => [m.key, m]));
  assert.equal(meta['toy.block_count'].raw.readUInt32LE(), 2);
  assert.deepEqual(meta['toy.per_block'].items.map((b) => b.readUInt32LE()), [5, 6]);
  assert.equal(meta['toy.sections'].items.length, 3, 'a list that is not per block');
  assert.deepEqual(text(meta['fold.names']), ['output.weight', 'blk.0.a']);
  assert.equal(text(meta['tokenizer.ggml.tokens']).length, 4, 'tokens are not tensor names');
});

test('a cut must leave some blocks out and keep some', () => {
  assert.throws(() => cut(4), /4 of 4 blocks/);
  assert.throws(() => cut(0), /0 of 4 blocks/);
  assert.throws(() => readHeader(Buffer.from('nope')), /not a GGUF/);
  assert.throws(() => readHeader(model().subarray(0, 60)), RangeError);
});

test('the MTP count of a cut leaves out the blocks that were cut off, which are the last ones', () => {
  const mtp = (count, blocks) => {
    const meta = [...readHeader(model()).meta, { key: 'toy.nextn_predict_layers', type: 4, raw: u32(count) }];
    return cutMeta(meta, blocks).at(-1).raw.readUInt32LE();
  };
  assert.equal(mtp(1, 2), 0);
  assert.equal(mtp(2, 3), 1, 'one of the two is kept');
  assert.equal(mtp(0, 3), 0);
});

test('a cut says what its model was known by, and never against the header', () => {
  const { meta } = readHeader(model());
  const said = cutMeta(meta, 2, { 'toy.rank': 0, 'toy.gating': 2 }).slice(meta.length);
  assert.deepEqual(said.map((m) => [m.key, m.type, m.raw.readUInt32LE()]), [['toy.rank', 4, 0], ['toy.gating', 4, 2]]);
  const own = [...meta, { key: 'toy.gating', type: 4, raw: u32(2) }];
  assert.equal(cutMeta(own, 2, { 'toy.gating': 2 }).length, own.length, 'a key it has is not written twice');
  assert.throws(() => cutMeta(own, 2, { 'toy.gating': 1 }), /a toy.gating of its own, which is not 1/);
  assert.throws(() => cutMeta(meta, 2, { 'toy.per_block': 5 }), /a toy.per_block of its own/);
});

test('one part of a model in several is refused, a single part is not', () => {
  const split = (count) => cutMeta([...readHeader(model()).meta, { key: 'split.count', type: 2, raw: Buffer.from(Uint16Array.of(count).buffer) }], 2);
  assert.throws(() => split(3), /one of 3 parts/);
  assert.doesNotThrow(() => split(1));
});

test('a cut reads the header and the tensors it keeps, and no other', () => {
  const whole = model();
  const dir = mkdtempSync(join(tmpdir(), 'gguf-head-test-'));
  const asked = [];
  try {
    const target = join(dir, 'out.gguf');
    const read = (at, length) => {
      asked.push([at, at + length]);
      return whole.subarray(at, at + length);
    };
    cutRead(read, whole.length, target, 2);
    assert.deepEqual(readFileSync(target), cut(2), 'the same file as from the disk');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
  const data = Math.ceil(readHeader(whole).end / 32) * 32;
  assert.deepEqual(asked.slice(1).map(([from]) => (from - data) / 64), [0, 1, 2, 5], 'not blk.2 and blk.3');
});
