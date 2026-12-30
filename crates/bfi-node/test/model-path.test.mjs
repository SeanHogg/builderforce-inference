// `modelPath`: the weights come from the file, and the stream is let go once its header matched.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { BfiEngine, load, need, options, request, toyBytes, toyStream } from './addon.mjs';

const modelPath = need('BFI_TOY_GGUF');

/** The toy and then nothing, not even an end: only a cancel ends it. */
const stalled = () => {
  const bytes = readFileSync(modelPath);
  const seen = { cancelled: false };
  let at = 0;
  const stream = new ReadableStream({
    pull(controller) {
      if (at >= bytes.length) return new Promise(() => {});
      controller.enqueue(new Uint8Array(bytes.subarray(at, (at += 1 << 16))));
    },
    cancel() {
      seen.cancelled = true;
    },
  });
  return { stream, seen };
};

const answer = async (engine) => JSON.parse(await engine.chat(request(4), () => {})).choices[0].message.content;

test('the weights come from the file, and its stream is cancelled, not the draft after it', options, async () => {
  const engine = await BfiEngine.create({ backend: 'cpu' });
  try {
    const whole = await load(engine);
    const expected = await answer(engine);

    const { stream, seen } = stalled();
    const progress = [];
    const draftModel = { chunks: toyStream(), totalBytes: toyBytes() };
    const info = await engine.load(stream, toyBytes(), (loaded, total) => progress.push([loaded, total]), { modelPath, draftModel });
    assert.equal(seen.cancelled, true);
    assert.equal(info.params, whole.params);
    assert.equal(info.experts, undefined, 'the toy has none');
    assert.equal(info.draftModel?.loaded, true, JSON.stringify(info));
    // The model's progress comes before the draft's, and counts its weights without the header.
    const weights = progress[0][1];
    assert.ok(weights < toyBytes(), `${weights} bytes of weights`);
    assert.ok(progress.some(([loaded, total]) => loaded === weights && total === weights), 'all of them were counted');
    assert.equal(await answer(engine), expected);
  } finally {
    engine.dispose();
  }
});

/** `chunks` in a stream that fails after the last of them. */
const failing = (chunks) => {
  const left = [...chunks];
  return new ReadableStream({
    pull(controller) {
      if (left.length === 0) throw new Error('gone');
      controller.enqueue(left.shift());
    },
  });
};

test('regression: a stream that fails once the file has taken over fails no load, and the draft follows', options, async () => {
  const engine = await BfiEngine.create({ backend: 'cpu' });
  try {
    // One chunk has all of the header, so the failure is never the model's.
    const stream = failing([new Uint8Array(readFileSync(modelPath))]);
    const draftModel = { chunks: toyStream(), totalBytes: toyBytes() };
    const info = await engine.load(stream, toyBytes(), undefined, { modelPath, draftModel });
    assert.equal(info.draftModel?.loaded, true, JSON.stringify(info));
  } finally {
    engine.dispose();
  }
});

/** An `adapter_model.safetensors` of rank 1 for the toy's first `q_proj`, 128 wide on both sides. */
const adapterBytes = () => {
  const name = (part) => `model.layers.0.self_attn.q_proj.lora_${part}.weight`;
  const header = JSON.stringify({
    [name('A')]: { dtype: 'F32', shape: [1, 128], data_offsets: [0, 512] },
    [name('B')]: { dtype: 'F32', shape: [128, 1], data_offsets: [512, 1024] },
  });
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(header.length));
  return new Uint8Array(Buffer.concat([length, Buffer.from(header), Buffer.from(new Float32Array(256).fill(0.1).buffer)]));
};

test('with an adapter it is the stream of the model that is cancelled', options, async () => {
  const engine = await BfiEngine.create({ backend: 'cpu' });
  try {
    const bytes = adapterBytes();
    const loraAdapter = () => ({ chunks: new Blob([bytes]).stream(), totalBytes: bytes.length, config: { r: 1 } });
    await engine.load(toyStream(), toyBytes(), undefined, { loraAdapter: loraAdapter() });
    const expected = await answer(engine);

    const { stream, seen } = stalled();
    const info = await engine.load(stream, toyBytes(), undefined, { modelPath, loraAdapter: loraAdapter() });
    assert.equal(seen.cancelled, true);
    assert.equal(info.loraAdapter?.targets, 1, JSON.stringify(info));
    assert.equal(await answer(engine), expected);
  } finally {
    engine.dispose();
  }
});

test('a path to another file fails the load and lets the stream go', options, async () => {
  const engine = await BfiEngine.create({ backend: 'cpu' });
  try {
    const other = new Uint8Array(readFileSync(modelPath));
    other[other.indexOf(0x71)] ^= 1; // the first "q" of the header
    let cancelled = false;
    const chunks = new ReadableStream({
      start: (controller) => controller.enqueue(other),
      cancel() {
        cancelled = true;
      },
    });
    await assert.rejects(engine.load(chunks, other.length, undefined, { modelPath }), {
      message: /^load_failed: modelPath .* is not the file of this stream: their headers differ/,
    });
    assert.equal(cancelled, true);
    await load(engine); // and the engine goes on
  } finally {
    engine.dispose();
  }
});

test('a misspelled expertMemory is an error, not a default', options, async () => {
  const engine = await BfiEngine.create({ backend: 'cpu' });
  try {
    await assert.rejects(engine.load(toyStream(), toyBytes(), undefined, { modelPath, expertMemory: '24 parsecs' }), {
      message: /^load_failed: expertMemory=/,
    });
  } finally {
    engine.dispose();
  }
});
