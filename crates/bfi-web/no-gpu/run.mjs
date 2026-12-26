#!/usr/bin/env node
/**
 * What an `auto` engine of `pkg/` says in a real browser that gives it no GPU: `no_gpu` when
 * there is none, `gpu_unavailable` when there is one that fails. A refused device must not
 * end the module either: the last engine of the page still gets the GPU.
 *
 *   npm run build && node no-gpu/run.mjs <toy.gguf>
 *
 * The toy model is what crates/bfi-engine/tests/device_lost.rs writes to target/tmp.
 */
import assert from 'node:assert/strict';
import { basename, dirname, resolve } from 'node:path';

import { inChrome, inCrate } from '../in-chrome.mjs';

const toy = resolve(process.argv[2] ?? 'toy.gguf');

const PAGE = `<!doctype html><meta charset="utf-8"><script type="module">
const found = {};
const refuse = (why) => () => Promise.reject(new Error(why));
// [where, what it is replaced by] for one engine each.
const cases = {
  'no navigator.gpu': [Navigator.prototype, 'gpu', { get: () => undefined }],
  'no adapter': [GPU.prototype, 'requestAdapter', { value: async () => null }],
  'the adapter request fails': [GPU.prototype, 'requestAdapter', { value: refuse('adapter trouble') }],
  'the device request fails': [GPUAdapter.prototype, 'requestDevice', { value: refuse('device trouble') }],
  'a working GPU': [window, 'unchanged', { value: true }],
};
try {
  const { default: init, BfiEngine } = await import('/pkg/bfi_web.js');
  await init({ module_or_path: '/pkg/bfi_web_bg.wasm' });
  for (const [name, [on, key, as]] of Object.entries(cases)) {
    const before = Object.getOwnPropertyDescriptor(on, key);
    Object.defineProperty(on, key, { ...as, configurable: true });
    const engine = await BfiEngine.create({ backend: 'auto' });
    const explicit = await BfiEngine.create({ backend: 'webgpu' }).then((e) => e.backend, (e) => String(e?.message ?? e));
    if (before) Object.defineProperty(on, key, before);
    const file = await fetch('/model/${basename(toy)}');
    const { backend, fallback } = await engine.load(file.body, Number(file.headers.get('content-length')));
    found[name] = { backend, fallback, explicit };
    engine.unload();
  }
} catch (e) {
  found.error = String(e?.stack ?? e);
}
await fetch('/result', { method: 'POST', body: JSON.stringify(found) });
</script>`;

const found = await inChrome({
  pages: { '/': PAGE },
  dirs: { '/pkg/': inCrate('pkg'), '/model/': dirname(toy) },
  args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader'],
});
console.log(JSON.stringify(found, null, 2));
assert.equal(found.error, undefined);
for (const [name, code, detail] of [
  ['no navigator.gpu', 'no_gpu', /navigator\.gpu is missing/],
  ['no adapter', 'no_gpu', /no WebGPU adapter/],
  ['the adapter request fails', 'gpu_unavailable', /adapter trouble/],
  ['the device request fails', 'gpu_unavailable', /device/],
]) {
  const { backend, fallback, explicit } = found[name];
  assert.equal(backend, 'cpu', name);
  assert.equal(fallback?.code, code, name);
  assert.match(fallback.detail, detail, name);
  assert.match(explicit, /^webgpu_unavailable: /, name);
}
assert.deepEqual(found['a working GPU'], { backend: 'webgpu', explicit: 'webgpu' });
