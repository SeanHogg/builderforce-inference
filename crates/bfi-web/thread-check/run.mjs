#!/usr/bin/env node
/**
 * The THREADED artifact's proof, in a real browser: serve `pkg-threads/` with the
 * cross-origin-isolation headers wasm threads need (COOP same-origin + COEP
 * require-corp), open it in headless Chrome, and inside a dedicated worker — where hosts
 * run bfi — start the rayon pool and run `threadCheck`: a Q1_0 matmul on the pool,
 * bit-compared with the same matmul on one thread, plus a broadcast every pool thread must
 * answer.
 * The page POSTs the result back; this prints it and exits non-zero unless it holds.
 *
 *   node crates/bfi-web/build-threads.mjs && node crates/bfi-web/thread-check/run.mjs
 *
 * `CHROME` overrides the browser path. `THREADS` caps the pool (default: all cores).
 */
import { existsSync } from 'node:fs';
import { isDeepStrictEqual } from 'node:util';

import { generalRecipe } from '../../../scripts/embed-recipe.mjs';
import { inChrome, inCrate } from '../in-chrome.mjs';

const pkgDir = inCrate('pkg-threads');
if (!existsSync(inCrate('pkg-threads', 'bfi_web.js'))) {
  console.error('pkg-threads/ is missing — run `node crates/bfi-web/build-threads.mjs` first.');
  process.exit(2);
}

const PAGE = `<!doctype html><meta charset="utf-8"><script type="module">
const report = (body) => fetch('/result', { method: 'POST', body: JSON.stringify(body) });
const worker = new Worker('/worker.js', { type: 'module' });
worker.onmessage = (e) => report(e.data);
worker.onerror = (e) => report({ error: String(e.message ?? e) });
worker.postMessage({ threads: ${Number(process.env.THREADS) || 0} });
</script>`;

const WORKER = `
self.onmessage = async (e) => {
  try {
    const mod = await import('/pkg/bfi_web.js');
    await mod.default({ module_or_path: '/pkg/bfi_web_bg.wasm' });
    const n = e.data.threads || navigator.hardwareConcurrency || 4;
    await mod.initThreads(n);
    const check = mod.threadCheck(2048);
    const support = await mod.BfiEngine.support();
    postMessage({ crossOriginIsolated: self.crossOriginIsolated, hardwareConcurrency: navigator.hardwareConcurrency, check, ...support.backends, embedding: support.embedding });
  } catch (err) {
    postMessage({ error: String(err && err.stack || err) });
  }
};`;

const result = await inChrome({
  pages: { '/': PAGE, '/worker.js': WORKER },
  dirs: { '/pkg/': pkgDir },
  headers: {
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
    'Cross-Origin-Resource-Policy': 'same-origin',
  },
  args: ['--disable-gpu'],
}).catch((e) => {
  console.log(`${e.message}. initThreads and threadCheck wait for every pool worker, so a worker that never started looks like this; so does a browser that never loaded the page.`);
  process.exit(3);
});
const { check, cpu, webgpu } = result;
// This build has no GPU engine, so its record lists nothing for one.
const lists = cpu?.architectures.length > 0 && cpu.weightTypes.length > 0 && !webgpu.supported && !webgpu.architectures.length && !webgpu.weightTypes.length;
const ok = lists && !result.error && isDeepStrictEqual(result.embedding, generalRecipe('bfi-web')) && check?.identical === true && check.threads > 1 && check.threadsUsed === check.threads && cpu.threads > 1;
console.log(JSON.stringify(result, null, 2));
process.exit(ok ? 0 : 1);
