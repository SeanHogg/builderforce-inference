import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';

import { BfiEngine, hooks, options } from './addon.mjs';

const workerData = { face: fileURLToPath(new URL('../index.js', import.meta.url)), addon: process.env.BFI_NODE_ADDON };
const ASK = `
  const { parentPort, workerData } = require('node:worker_threads');
  const { BfiEngine } = require(workerData.face).loadBfiNode(workerData.addon);
  const answer = BfiEngine.support();
  parentPort.postMessage('asked');
  answer.then((s) => parentPort.postMessage(s), (e) => parentPort.postMessage(String(e)));
`;

/** A worker that calls support(): when it has asked, and what it was answered. */
const worker = () => {
  const thread = new Worker(ASK, { eval: true, workerData });
  const message = (wanted) =>
    new Promise((resolve, reject) => {
      thread.on('message', (m) => wanted(m) && resolve(m));
      thread.on('error', reject);
    });
  return { asked: message((m) => m === 'asked'), answer: message((m) => m !== 'asked') };
};

// libuv has 4 threads unless told otherwise: 6 probes on them would leave none for a file.
test('regression: workers that probe a slow driver share one probe and leave Node its threads', options, async () => {
  hooks.testHoldProbes(true);
  const mine = BfiEngine.support();
  const workers = Array.from({ length: 6 }, worker);
  await Promise.all(workers.map(({ asked }) => asked));
  assert.match(await readFile(workerData.face, 'utf8'), /BfiEngine/);
  hooks.testHoldProbes(false);
  const record = await mine;
  assert.equal(record.contractVersion, 2);
  for (const { answer } of workers) assert.deepEqual(await answer, record);
  assert.equal(hooks.testProbes(), 1);
  await BfiEngine.support();
  assert.equal(hooks.testProbes(), 2, 'an answered probe is not kept');
});
