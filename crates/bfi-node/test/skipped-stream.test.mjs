// What `load` does with a stream the engine needs no more of (`modelPath`), the addon a stand-in.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { setImmediate as turn } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const standIn = fileURLToPath(new URL('./stand-in-addon.cjs', import.meta.url));
const { engines } = require(standIn);
const { BfiEngine } = require('../index.js').loadBfiNode(standIn);

const options = { timeout: 10_000 };
const bytes = (text) => new TextEncoder().encode(text);

/** A stream of one chunk, which then waits until the test ends or fails it. */
function waiting(text) {
  const seen = { cancelled: false };
  const stream = new ReadableStream({
    start(controller) {
      seen.controller = controller;
      controller.enqueue(bytes(text));
    },
    cancel() {
      seen.cancelled = true;
    },
  });
  return { stream, seen };
}

const whole = (text) => new Blob([text]).stream();

/** A stream of a host's own, whose reader has `extra` beside what `load` cannot do without. */
const ownStream = (text, extra) => {
  const left = [bytes(text)];
  const read = async () => (left.length ? { done: false, value: left.shift() } : { done: true });
  return { getReader: () => ({ read, releaseLock() {}, ...extra }) };
};

/** A load of `chunks` that has begun, and the engine it runs on. */
async function begun(chunks, more) {
  const engine = await BfiEngine.create();
  const native = engines.at(-1);
  const loaded = engine.load(chunks, 1, undefined, { modelPath: 'model.gguf', ...more });
  const finish = async () => {
    native.emit('done', '{"backend":"cpu"}');
    assert.deepEqual(await loaded, { backend: 'cpu' });
  };
  const until = async (last) => {
    while (native.got.at(-1) !== last) await turn();
  };
  return { native, loaded, finish, until };
}

for (const order of ['before', 'after']) {
  test(`regression: a stream that fails ${order} the engine lets it go does not hold up the draft's`, options, async () => {
    const { stream, seen } = waiting('model');
    const { native, finish, until } = await begun(stream, { draftModel: { chunks: whole('draft'), totalBytes: 5 } });
    await until('chunk model');
    if (order === 'before') {
      seen.controller.error(new Error('gone'));
      await until('fail gone');
      await turn();
      native.emit('skip', '0');
    } else {
      // Both in one turn: the read in flight sees the failure.
      seen.controller.error(new Error('gone'));
      native.emit('skip', '0');
    }
    await until('end');
    assert.deepEqual(native.got, ['chunk model', 'fail gone', 'chunk draft', 'end']);
    await finish();
  });
}

test('a stream that fails while it is needed ends the load, and the draft is not read', options, async () => {
  const { stream, seen } = waiting('model');
  const draft = waiting('draft');
  const { native, loaded, until } = await begun(stream, { draftModel: { chunks: draft.stream, totalBytes: 5 } });
  await until('chunk model');
  seen.controller.error(new Error('gone'));
  await until('fail gone');
  native.emit('error', 'load_failed: stream errored: gone');
  await assert.rejects(loaded, { message: 'load_failed: stream errored: gone' });
  assert.deepEqual(native.got, ['chunk model', 'fail gone']);
  assert.equal(draft.stream.locked, false, 'the caller keeps it');
});

test('regression: a reader without a cancel that returns a promise fails no load', options, async () => {
  const throws = () => {
    throw new Error('no');
  };
  for (const extra of [{}, { cancel: () => undefined }, { cancel: throws }]) {
    const { native, finish, until } = await begun(ownStream('model', extra));
    await until('end');
    native.emit('skip', '0');
    await finish();

    const failed = await begun(ownStream('model', extra));
    await failed.until('end');
    failed.native.emit('error', 'load_failed: no');
    await assert.rejects(failed.loaded, { message: 'load_failed: no' });
  }
});

test('with an adapter the model is the second stream, and only that one is let go', options, async () => {
  const { stream, seen } = waiting('model');
  const loraAdapter = { chunks: whole('adapter'), totalBytes: 7, config: { r: 1 } };
  const { native, finish, until } = await begun(stream, { loraAdapter });
  await until('chunk model');
  native.emit('skip', '1');
  await until('end');
  assert.equal(seen.cancelled, true);
  assert.deepEqual(native.got, ['chunk adapter', 'end', 'chunk model', 'end']);
  assert.deepEqual(native.options, { modelPath: 'model.gguf', loraAdapter: { totalBytes: 7, config: { r: 1 } } });
  await finish();
});
