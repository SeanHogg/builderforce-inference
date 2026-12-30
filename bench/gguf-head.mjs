// A GGUF with only the first blocks of another one: the real weights of a model whose float
// reference fits in no CI runner, as a small file that bfi and llama.cpp both load
// (bench/models.mjs, `blocks`). Its text means nothing; its log-probs can be compared.
import { closeSync, openSync, readSync, writeSync } from 'node:fs';

const [U16, U32, STRING, ARRAY] = [2, 4, 8, 9];
/** Bytes of a value, by GGUF type id; strings and arrays carry their length. */
const SIZES = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
const COPY = 1 << 24;

/** Bytes `at`.. of `fd`, as many as there are up to `length`. */
function bytesAt(fd, at, length) {
  const b = Buffer.alloc(length);
  return b.subarray(0, readSync(fd, b, 0, length, at));
}

/** A cursor over the header bytes `b`. */
function cursor(b) {
  const c = {
    at: 0,
    take: (n) => {
      if (c.at + n > b.length) throw new RangeError('the header goes on');
      c.at += n;
      return b.subarray(c.at - n, c.at);
    },
    u32: () => c.take(4).readUInt32LE(),
    u64: () => Number(c.take(8).readBigUInt64LE()),
    str: () => c.take(c.u64()).toString('utf8'),
    /** The raw bytes of one value of type `t`. */
    raw: (t) => {
      const from = c.at;
      if (t === STRING) c.take(c.u64());
      else if (t in SIZES) c.take(SIZES[t]);
      else throw new Error(`GGUF value type ${t}`);
      return b.subarray(from, c.at);
    },
  };
  return c;
}

/** `{ version, meta: [{ key, type, raw | of, items }], tensors: [{ name, dims, type, offset }], end }`. */
export function readHeader(b) {
  const c = cursor(b);
  if (c.take(4).toString('latin1') !== 'GGUF') throw new Error('not a GGUF');
  const version = c.u32();
  const [nTensors, nMeta] = [c.u64(), c.u64()];
  const meta = Array.from({ length: nMeta }, () => {
    const [key, type] = [c.str(), c.u32()];
    if (type !== ARRAY) return { key, type, raw: c.raw(type) };
    const [of, count] = [c.u32(), c.u64()];
    return { key, type, of, items: Array.from({ length: count }, () => c.raw(of)) };
  });
  const tensors = Array.from({ length: nTensors }, () => {
    const name = c.str();
    const dims = Array.from({ length: c.u32() }, () => c.u64());
    return { name, dims, type: c.u32(), offset: c.u64() };
  });
  return { version, meta, tensors, end: c.at };
}

const u32 = (x) => {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(x);
  return b;
};
const u64 = (x) => {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(BigInt(x));
  return b;
};
const str = (s) => [u64(Buffer.byteLength(s)), Buffer.from(s)];

/** The header bytes of `readHeader`'s result. */
export function writeHeader({ version, meta, tensors }) {
  const value = (m) => (m.type === ARRAY ? [u32(m.of), u64(m.items.length), ...m.items] : [m.raw]);
  return Buffer.concat([
    Buffer.from('GGUF'), u32(version), u64(tensors.length), u64(meta.length),
    ...meta.flatMap((m) => [...str(m.key), u32(m.type), ...value(m)]),
    ...tensors.flatMap((t) => [...str(t.name), u32(t.dims.length), ...t.dims.map(u64), u32(t.type), u64(t.offset)]),
  ]);
}

/** The block a tensor name belongs to, -1 for one outside the blocks. */
const blockOf = (name) => Number(/^blk\.(\d+)\./.exec(name)?.[1] ?? -1);

/**
 * The metadata of a model cut to `blocks`: the count, how many of them are MTP blocks (a model's
 * last ones, which llama.cpp does not run), lists with an item per block, and lists of tensor names.
 * `says` are u32 keys the cut is given, `{ key: number }`: what engines know of the whole model by
 * its number of blocks, and would no longer know. One the model has with another value is refused.
 */
export function cutMeta(meta, blocks, says = {}) {
  const given = Object.entries(says).filter(([key, n]) => {
    const own = meta.find((m) => m.key === key);
    if (own && !(own.type === U32 && own.raw.readUInt32LE() === n)) throw new Error(`the model has a ${key} of its own, which is not ${n}`);
    return !own;
  });
  return [...cutKeys(meta, blocks), ...given.map(([key, n]) => ({ key, type: U32, raw: u32(n) }))];
}

/** The keys of `meta`, as a model of its first `blocks` blocks has them. */
function cutKeys(meta, blocks) {
  const arch = meta.find((m) => m.key === 'general.architecture').raw.subarray(8).toString('utf8');
  const count = meta.find((m) => m.key === `${arch}.block_count`);
  if (count?.type !== U32) throw new Error(`no u32 ${arch}.block_count`);
  const all = count.raw.readUInt32LE();
  if (!(blocks > 0 && blocks < all)) throw new Error(`${blocks} of ${all} blocks`);
  const parts = meta.find((m) => m.key === 'split.count');
  if (parts?.type === U16 && parts.raw.readUInt16LE() > 1) throw new Error(`one of ${parts.raw.readUInt16LE()} parts of a model: the tensors of the others would be missing`);
  return meta.map((m) => {
    if (m === count) return { ...m, raw: u32(blocks) };
    if (m.key === `${arch}.nextn_predict_layers` && m.type === U32) return { ...m, raw: u32(Math.max(0, m.raw.readUInt32LE() - (all - blocks))) };
    if (m.type !== ARRAY) return m;
    if (m.key.startsWith(`${arch}.`) && m.items.length === all) return { ...m, items: m.items.slice(0, blocks) };
    if (m.of === STRING && !m.key.startsWith('tokenizer.')) return { ...m, items: m.items.filter((s) => blockOf(s.subarray(8).toString('utf8')) < blocks) };
    return m;
  });
}

/** The header of what `read` reads. Its length is not known: twice as much until it is all there. */
function headerOf(read, size) {
  for (let length = COPY; ; length *= 2) {
    try {
      return readHeader(read(0, Math.min(length, size)));
    } catch (e) {
      if (!(e instanceof RangeError) || length >= size) throw e;
    }
  }
}

/** Write the first `blocks` blocks of the file `source`, `size` bytes long, and every tensor outside the blocks to `target`; `says` as in cutMeta. */
export function cutGguf(source, size, target, blocks, says) {
  const from = openSync(source, 'r');
  try {
    cutRead((at, length) => bytesAt(from, at, length), size, target, blocks, says);
  } finally {
    closeSync(from);
  }
}

/** The same for a GGUF that `read(at, length)` gives the bytes of, no more than COPY of the tensors at a time. */
export function cutRead(read, size, target, blocks, says) {
  const to = openSync(target, 'w');
  try {
    const header = headerOf(read, size);
    const align = header.meta.find((m) => m.key === 'general.alignment')?.raw.readUInt32LE() ?? 32;
    const up = (x) => Math.ceil(x / align) * align;
    const data = up(header.end);
    // a tensor's bytes, padding included, go up to the next one's
    const starts = [...header.tensors.map((t) => t.offset), size - data].sort((a, b) => a - b);
    let offset = 0;
    const kept = header.tensors.filter((t) => blockOf(t.name) < blocks).map((t) => {
      const length = starts.find((s) => s > t.offset) - t.offset;
      const moved = { ...t, from: data + t.offset, length, offset };
      offset = up(offset + length);
      return moved;
    });
    const head = writeHeader({ ...header, meta: cutMeta(header.meta, blocks, says), tensors: kept });
    const base = up(head.length);
    writeSync(to, Buffer.concat([head, Buffer.alloc(base - head.length)]));
    for (const t of kept) {
      for (let done = 0; done < t.length; done += COPY) writeSync(to, read(t.from + done, Math.min(COPY, t.length - done)), 0, undefined, base + t.offset + done);
    }
    // the last tensor may be short of its padding, which readers expect
    const end = base + offset;
    const written = base + kept.at(-1).offset + kept.at(-1).length;
    if (end > written) writeSync(to, Buffer.alloc(end - written), 0, undefined, written);
  } finally {
    closeSync(to);
  }
}
