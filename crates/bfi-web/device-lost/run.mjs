#!/usr/bin/env node
/**
 * A GPU device lost under `pkg/` in a real browser: `GPUDevice.destroy()` in the middle of
 * a turn, on Chrome's software WebGPU adapter. The turn and every later call must reject
 * `webgpu_unavailable:` (what hosts drop a dead GPU engine on), and a new engine in the
 * same page must work on a new device. Then a GPU that neither answers nor reports a loss:
 * only the engine's own timer can end that turn. Last a browser that never opens the GPU.
 *
 *   npm run build && node device-lost/run.mjs <toy.gguf>
 *
 * The toy model is what crates/bfi-engine/tests/device_lost.rs writes to target/tmp.
 */
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { basename, dirname, resolve } from 'node:path';

import { inChrome, inCrate } from '../in-chrome.mjs';

const toy = process.argv[2] && resolve(process.argv[2]);
if (!toy || !existsSync(toy) || !existsSync(inCrate('pkg', 'bfi_web.js'))) {
  console.error('usage: node device-lost/run.mjs <toy.gguf>, after `npm run build`');
  process.exit(2);
}

const PAGE = `<!doctype html><meta charset="utf-8"><script type="module">
const devices = [];
const request = GPUAdapter.prototype.requestDevice;
GPUAdapter.prototype.requestDevice = async function (...args) {
  const device = await request.apply(this, args);
  devices.push(device);
  return device;
};
const timers = new Map();
const intervals = [];
const { setInterval: start, clearInterval: stop } = window;
window.setInterval = (tick, every) => {
  const id = start(tick, every);
  timers.set(id, tick);
  intervals.push(every);
  return id;
};
window.clearInterval = (id) => {
  timers.delete(id);
  stop(id);
};
const steps = {};
const step = async (name, run) => {
  const hung = new Promise((_, reject) => setTimeout(() => reject(new Error('hung')), 60_000));
  steps[name] = await Promise.race([run(), hung]).then((v) => 'ok ' + v, (e) => String(e?.message ?? e));
};
// The page's clock is moved 5 s ahead with each tick of the engine's timers: ten minutes
// pass in seconds. Notes how many ticks it took.
const hurried = async (run) => {
  const clock = performance.now.bind(performance);
  let ahead = 0;
  performance.now = () => clock() + ahead;
  let waiting = true;
  let ticks = 0;
  const running = run().finally(() => (waiting = false));
  const ticking = (async () => {
    for (; waiting && ticks < 500; ticks++) {
      await new Promise((next) => setTimeout(next, 10));
      ahead += 5000;
      timers.forEach((tick) => tick());
    }
  })();
  try {
    return await running;
  } finally {
    await ticking;
    steps.ticks = ticks;
    delete performance.now;
  }
};
try {
  const { default: init, BfiEngine } = await import('/pkg/bfi_web.js');
  await init({ module_or_path: '/pkg/bfi_web_bg.wasm' });
  const load = async (engine) => {
    const file = await fetch('/model/${basename(toy)}');
    return (await engine.load(file.body, Number(file.headers.get('content-length')))).backend;
  };
  const chat = async (engine, max_tokens, onChunk = () => {}) => {
    const request = { stream: true, max_tokens, temperature: 0, messages: [{ role: 'user', content: 'hi' }] };
    return JSON.parse(await engine.chat(JSON.stringify(request), onChunk)).usage.completion_tokens;
  };
  const first = await BfiEngine.create({ backend: 'webgpu' });
  await step('load', () => load(first));
  await step('chat', () => chat(first, 4));
  const lose = () => devices[0].destroy();
  const timer = setTimeout(lose, 1000);
  await step('chat it is lost under', () => chat(first, 3000, lose));
  clearTimeout(timer);
  await step('chat after', () => chat(first, 4));
  await step('load after', () => load(first));
  let second;
  await step('a new engine', async () => (second = await BfiEngine.create({ backend: 'webgpu' })).backend);
  await step('its load', () => load(second));
  await step('its chat', () => chat(second, 4));
  await step('the old engine still', () => chat(first, 4));
  // No readback answers any more, so nothing wakes the turn.
  await step('a chat the GPU never answers', async () => {
    const map = GPUBuffer.prototype.mapAsync;
    GPUBuffer.prototype.mapAsync = () => new Promise(() => {});
    intervals.length = 0;
    try {
      return await hurried(() => chat(second, 4));
    } finally {
      steps.intervals = [...intervals];
      steps.intervalsLeft = timers.size;
      GPUBuffer.prototype.mapAsync = map;
    }
  });
  steps.devices = devices.length;
  // The browser never answers a request for the adapter, or for the device.
  const never = () => new Promise(() => {});
  const silent = async (name, on, method, run) => {
    const answers = on[method];
    on[method] = never;
    await step(name, () => hurried(run));
    on[method] = answers;
    steps.openTicks = [...(steps.openTicks ?? []), steps.ticks];
  };
  const create = async (backend) => (await BfiEngine.create({ backend })).backend;
  steps.turnTicks = steps.ticks;
  await silent('no device', GPUAdapter.prototype, 'requestDevice', () => create('webgpu'));
  await silent('no device, auto', GPUAdapter.prototype, 'requestDevice', () => create('auto'));
  await silent('no adapter', GPU.prototype, 'requestAdapter', () => create('webgpu'));
  await silent('support without an answer', GPU.prototype, 'requestAdapter', async () => {
    const { webgpu, cpu } = (await BfiEngine.support()).backends;
    return [webgpu.supported, webgpu.reason, cpu.supported].join();
  });
  steps.openIntervalsLeft = timers.size;
  await step('a new engine once the browser answers', () => create('webgpu'));
} catch (e) {
  steps.error = String(e?.stack ?? e);
}
await fetch('/result', { method: 'POST', body: JSON.stringify(steps) });
</script>`;

const steps = await inChrome({
  pages: { '/': PAGE },
  dirs: { '/pkg/': inCrate('pkg'), '/model/': dirname(toy) },
  args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader'],
  timeoutMs: 400_000,
});
console.log(JSON.stringify(steps, null, 2));
const unavailable = /^webgpu_unavailable: /;
assert.equal(steps.error, undefined);
assert.equal(steps.load, 'ok webgpu');
assert.equal(steps.chat, 'ok 4');
for (const name of ['chat it is lost under', 'chat after', 'load after', 'the old engine still']) assert.match(steps[name], unavailable, name);
assert.equal(steps['a new engine'], 'ok webgpu');
assert.equal(steps['its load'], 'ok webgpu');
assert.equal(steps['its chat'], 'ok 4');
assert.equal(steps.devices, 2);
assert.match(steps['a chat the GPU never answers'], /^webgpu_unavailable: .*no answer for 600 s/);
assert.deepEqual(steps.intervals, [5000], 'one timer for the turn');
assert.equal(steps.intervalsLeft, 0, 'cleared when the turn ends');
assert.ok(steps.turnTicks >= 100, `ended after ${steps.turnTicks} ticks, before its limit`);
const closed = 'the GPU did not open within its limit of 24 s';
assert.equal(steps['no device'], `webgpu_unavailable: ${closed}`);
assert.equal(steps['no device, auto'], 'ok cpu');
assert.equal(steps['no adapter'], `webgpu_unavailable: ${closed}`);
assert.equal(steps['support without an answer'], `ok false,${closed},true`);
for (const ticks of steps.openTicks) assert.ok(ticks >= 3 && ticks <= 7, `opening ended after ${ticks} ticks of 5 s`);
assert.equal(steps.openIntervalsLeft, 0, 'cleared when opening ends');
assert.equal(steps['a new engine once the browser answers'], 'ok webgpu');
